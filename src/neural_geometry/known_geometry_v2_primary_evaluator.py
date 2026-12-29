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
from neural_geometry.formal_metrics import validate_formal_metric_protocol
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
from neural_geometry.known_geometry_v2_calibration_runner import (
    LOCK_FILENAME as CALIBRATION_LOCK_FILENAME,
    _cluster_indices,
    _condition_map,
    _finite_number,
    validate_calibration_lock,
    validate_calibration_package,
)
from neural_geometry.known_geometry_v2_development_runner import (
    EXPECTED_CONDITION_IDS,
    NUMERIC_ROUND_DIGITS,
    _metric_record,
    _missing_indices,
    _noisy_points,
    _support_digest,
)
from neural_geometry.known_geometry_v2_preregistration import (
    V2_PREREGISTRATION_SPEC_CANONICAL_SHA256,
    V2_PREREGISTRATION_SPEC_PATH,
    validate_known_geometry_v2_preregistration_spec,
)
from neural_geometry.known_geometry_v2_redesign import (
    V1_PROTOCOL_PATH,
    V2_REDESIGN_SPEC_PATH,
)


PRIMARY_PREFLIGHT_SCHEMA_VERSION = "sno.known_geometry_v2_primary_evaluator_preflight.v1"
PRIMARY_SUMMARY_SCHEMA_VERSION = "sno.known_geometry_v2_primary_evaluation_summary.v1"
PRIMARY_SUMMARY_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_primary_evaluation_summary_validation.v1"
)
PRIMARY_PACKAGE_MANIFEST_SCHEMA_VERSION = (
    "sno.known_geometry_v2_primary_evaluation_package_manifest.v1"
)
PRIMARY_PACKAGE_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_primary_evaluation_package_validation.v1"
)
PRIMARY_EVALUATOR_IMPLEMENTATION_ID = "known_geometry_v2_primary_evaluator_v1"
PRIMARY_EVIDENCE_CLASS = "HELD_OUT_SYNTHETIC_KNOWN_GEOMETRY_V2_PRIMARY_EVALUATION"
PRIMARY_CLAIM_CLASSIFICATION = (
    "v2_held_out_synthetic_primary_evaluation_not_replication_model_or_scientific_evidence"
)
SUMMARY_FILENAME = "primary_evaluation_summary.json"
MANIFEST_FILENAME = "report_package_manifest.json"
EXPECTED_PACKAGE_FILES = {SUMMARY_FILENAME, MANIFEST_FILENAME}
AUTHORIZATION_FLAG = "--authorize-v2-primary-evaluation"
PRIMARY_ROLE = "PRIMARY_EVALUATION"
SEED_NAMESPACES = (
    "latent_generation",
    "observation_noise",
    "missingness",
    "control_transform",
)
BOOTSTRAP_ENDPOINTS = (
    "preserve_recall",
    "reject_recall",
    "balanced_accuracy",
    "out_of_library_abstention_rate",
)

EVALUATOR_CONFIGURATION: dict[str, Any] = {
    "evaluator_implementation_id": PRIMARY_EVALUATOR_IMPLEMENTATION_ID,
    "authorized_input_role": PRIMARY_ROLE,
    "condition_ids": list(EXPECTED_CONDITION_IDS),
    "decision_rule": "PRESERVE_if_PS_v1_greater_than_or_equal_to_frozen_threshold_else_REJECT",
    "out_of_library_rule": "ABSTAIN_before_threshold_application",
    "scale_or_threshold_refit": "forbidden",
    "numeric_round_digits": NUMERIC_ROUND_DIGITS,
    "authorization_flag": AUTHORIZATION_FLAG,
    "expected_case_count": 1152,
    "expected_pair_observation_count": 106368,
    "expected_nuisance_cell_count": 12,
    "expected_case_count_per_cell": 96,
    "expected_cluster_count_per_family": 16,
    "bootstrap_randomness": "sha256_counter_modulo_v1",
    "bootstrap_endpoints": list(BOOTSTRAP_ENDPOINTS),
    "persisted_file_set": sorted(EXPECTED_PACKAGE_FILES),
    "raw_payload_persistence": "forbidden",
    "per_case_metric_persistence": "forbidden",
    "failure_preservation": "required",
    "retry_under_same_preregistration": "forbidden",
    "replication_access": "forbidden_unless_primary_passes",
    "model_inference": "forbidden",
}

PROHIBITED_SUMMARY_FIELDS = PROHIBITED_PERSISTED_FIELDS.union(
    {
        "case_records",
        "coordinates",
        "expected_values",
        "latent_instance_id",
        "metric_calculation_canonical_sha256",
        "metric_records",
        "observed_values",
        "observer_output_canonical_sha256",
        "pair_ids",
        "per_case_results",
        "primary_metric_value",
        "primary_metric_records",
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _primary_contract(preregistration: dict[str, Any]) -> dict[str, Any]:
    contract = preregistration.get("primary_evaluation_contract")
    if not isinstance(contract, dict):
        raise ValueError("missing primary evaluation contract")
    return contract


def _seed_contract(
    preregistration: dict[str, Any],
    cluster_index: int,
) -> dict[str, int]:
    support = _primary_contract(preregistration)["support"]
    support_indices = _cluster_indices(support["cluster_index_range"])
    if cluster_index not in support_indices:
        raise ValueError(f"cluster index is outside primary support: {cluster_index}")
    position = support_indices.index(cluster_index)
    seeds: dict[str, int] = {}
    for namespace in SEED_NAMESPACES:
        values = _cluster_indices(support["seed_namespaces"][namespace])
        if len(values) != len(support_indices):
            raise ValueError("primary seed namespace count mismatch")
        seeds[namespace] = values[position]
    return seeds


def _nuisance_cells(preregistration: dict[str, Any]) -> list[dict[str, Any]]:
    support = _primary_contract(preregistration)["support"]
    workload = support["workload"]
    cluster_count = len(_cluster_indices(support["cluster_index_range"]))
    condition_count = len(EXPECTED_CONDITION_IDS)
    point_count = int(GENERATOR_CONFIGURATION["point_count"])
    cells: list[dict[str, Any]] = []
    for noise_amplitude in workload["observation_noise_amplitudes"]:
        for missing_point_count in workload["missing_point_counts"]:
            retained = point_count - int(missing_point_count)
            pair_count = retained * (retained - 1) // 2
            cells.append(
                {
                    "cell_id": f"primary_nuisance_cell_{len(cells):02d}",
                    "observation_noise_amplitude": float(noise_amplitude),
                    "missing_point_count": int(missing_point_count),
                    "input_point_count": point_count,
                    "retained_point_count": retained,
                    "pair_observation_count_per_case": pair_count,
                    "case_count": condition_count * cluster_count,
                    "pair_observation_count": condition_count
                    * cluster_count
                    * pair_count,
                }
            )
    if len(cells) != int(workload["nuisance_cell_count"]):
        raise ValueError("primary nuisance-cell count drift")
    return cells


def _primary_case_vectors(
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
        raise ValueError(f"unsupported primary condition: {condition_id}")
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
        raise ValueError(f"unsupported primary transform: {transform_id}")
    observed_frame = {
        "frame_id": f"frame_{canonical_json_sha256(frame_core)[:20]}",
        **frame_core,
    }
    latent_instance_id = f"v2_primary_{family_id}_{seeds['latent_generation']}"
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
        "preregistration_spec_id": preregistration["preregistration_spec_id"],
        "split_role": PRIMARY_ROLE,
        "cluster_index": cluster_index,
        "cell_id": nuisance_cell["cell_id"],
        "condition_id": condition_id,
        "seeds": seeds,
        "scoring_support_canonical_sha256": binding[
            "scoring_support_canonical_sha256"
        ],
    }
    case_sha256 = canonical_json_sha256(case_identity)
    return expected, observed, {
        "support_case_id": f"known_geometry_v2_primary_case_v1_{case_sha256[:20]}",
        "support_case_canonical_sha256": case_sha256,
        "support_role": PRIMARY_ROLE,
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


def _score_primary_support(
    *,
    preregistration: dict[str, Any],
    protocol: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> list[dict[str, Any]]:
    scale = _finite_number(
        calibration_lock.get("selected_PS_v1_scale"),
        field="selected_PS_v1_scale",
    )
    threshold = _finite_number(
        calibration_lock.get("selected_PS_v1_threshold"),
        field="selected_PS_v1_threshold",
    )
    records: list[dict[str, Any]] = []
    support = _primary_contract(preregistration)["support"]
    for cell in _nuisance_cells(preregistration):
        for cluster_index in _cluster_indices(support["cluster_index_range"]):
            for condition_id in EXPECTED_CONDITION_IDS:
                expected, observed, record = _primary_case_vectors(
                    preregistration=preregistration,
                    protocol=protocol,
                    analysis_spec=analysis_spec,
                    condition_id=condition_id,
                    cluster_index=cluster_index,
                    nuisance_cell=cell,
                )
                metric_record = _metric_record(
                    expected=expected,
                    observed=observed,
                    record=record,
                    scale=scale,
                )
                metric_record["actual_decision"] = (
                    "ABSTAIN"
                    if metric_record["expected_decision"] == "ABSTAIN"
                    else (
                        "PRESERVE"
                        if float(metric_record["primary_metric_value"]) >= threshold
                        else "REJECT"
                    )
                )
                records.append(metric_record)
    return records


def _assert_primary_coverage(
    records: Sequence[dict[str, Any]],
    *,
    preregistration: dict[str, Any],
) -> None:
    support = _primary_contract(preregistration)["support"]
    cells = _nuisance_cells(preregistration)
    clusters = _cluster_indices(support["cluster_index_range"])
    expected_keys = {
        (cell["cell_id"], cluster_index, condition_id)
        for cell in cells
        for cluster_index in clusters
        for condition_id in EXPECTED_CONDITION_IDS
    }
    actual_keys = [
        (str(record.get("cell_id")), record.get("cluster_index"), str(record.get("condition_id")))
        for record in records
    ]
    if len(actual_keys) != len(set(actual_keys)) or set(actual_keys) != expected_keys:
        raise ValueError("primary records must cover every declared case exactly once")
    if len(records) != EVALUATOR_CONFIGURATION["expected_case_count"]:
        raise ValueError("primary case count mismatch")
    pair_count = sum(int(record["pair_count"]) for record in records)
    if pair_count != EVALUATOR_CONFIGURATION["expected_pair_observation_count"]:
        raise ValueError("primary pair-observation count mismatch")
    if any(record.get("support_role") != PRIMARY_ROLE for record in records):
        raise ValueError("primary support-role mismatch")


def _cell_summary(
    *,
    cell: dict[str, Any],
    records: Sequence[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    preserving = [record for record in records if record["expected_decision"] == "PRESERVE"]
    rejecting = [record for record in records if record["expected_decision"] == "REJECT"]
    abstaining = [record for record in records if record["expected_decision"] == "ABSTAIN"]
    if not preserving or not rejecting or not abstaining:
        raise ValueError("primary cell is missing an expected decision class")
    expected = [str(record["expected_decision"]) for record in records]
    actual = [str(record["actual_decision"]) for record in records]
    minimum_preserve = min(float(record["primary_metric_value"]) for record in preserving)
    maximum_reject = max(float(record["primary_metric_value"]) for record in rejecting)
    preserve_margin = minimum_preserve - threshold
    reject_margin = threshold - maximum_reject
    preserve_recall = sum(value == "PRESERVE" for value in (record["actual_decision"] for record in preserving)) / len(preserving)
    reject_recall = sum(value == "REJECT" for value in (record["actual_decision"] for record in rejecting)) / len(rejecting)
    abstention_rate = sum(value == "ABSTAIN" for value in (record["actual_decision"] for record in abstaining)) / len(abstaining)
    family_margins: list[dict[str, Any]] = []
    for family_id in ("stochastic_cycle", "stochastic_line"):
        family_preserving = [record for record in preserving if record["family_id"] == family_id]
        family_rejecting = [record for record in rejecting if record["family_id"] == family_id]
        family_margins.append(
            {
                "family_id": family_id,
                "minimum_two_sided_class_margin": min(
                    min(float(record["primary_metric_value"]) for record in family_preserving) - threshold,
                    threshold - max(float(record["primary_metric_value"]) for record in family_rejecting),
                ),
            }
        )
    return {
        "cell_id": cell["cell_id"],
        "observation_noise_amplitude": cell["observation_noise_amplitude"],
        "missing_point_count": cell["missing_point_count"],
        "primary_case_count": len(records),
        "primary_pair_observation_count": sum(int(record["pair_count"]) for record in records),
        "expected_decision_counts": {label: expected.count(label) for label in ("PRESERVE", "REJECT", "ABSTAIN")},
        "actual_decision_counts": {label: actual.count(label) for label in ("PRESERVE", "REJECT", "ABSTAIN")},
        "matched_decision_count": sum(left == right for left, right in zip(expected, actual)),
        "exact_control_decisions_passed": expected == actual,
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


def _point_estimates(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    groups = {
        label: [record for record in records if record["expected_decision"] == label]
        for label in ("PRESERVE", "REJECT", "ABSTAIN")
    }
    if any(not values for values in groups.values()):
        raise ValueError("primary support is missing a decision class")
    preserve = sum(record["actual_decision"] == "PRESERVE" for record in groups["PRESERVE"]) / len(groups["PRESERVE"])
    reject = sum(record["actual_decision"] == "REJECT" for record in groups["REJECT"]) / len(groups["REJECT"])
    abstain = sum(record["actual_decision"] == "ABSTAIN" for record in groups["ABSTAIN"]) / len(groups["ABSTAIN"])
    return {
        "preserve_recall": round(preserve, NUMERIC_ROUND_DIGITS),
        "reject_recall": round(reject, NUMERIC_ROUND_DIGITS),
        "balanced_accuracy": round((preserve + reject) / 2.0, NUMERIC_ROUND_DIGITS),
        "out_of_library_abstention_rate": round(abstain, NUMERIC_ROUND_DIGITS),
    }


def _type7_quantile(values: Sequence[float], probability: float) -> float:
    if not values or not 0.0 <= probability <= 1.0:
        raise ValueError("invalid type-7 quantile input")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _bootstrap_draw_index(
    *,
    seed: int,
    replicate_index: int,
    family_id: str,
    draw_index: int,
    cluster_count: int,
) -> int:
    label = f"{seed}|{replicate_index}|{family_id}|{draw_index}"
    integer = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")
    return integer % cluster_count


def _bootstrap_summary(
    records: Sequence[dict[str, Any]],
    *,
    preregistration: dict[str, Any],
) -> dict[str, Any]:
    contract = _primary_contract(preregistration)["uncertainty"]
    family_clusters: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for record in records:
        family_clusters.setdefault(str(record["family_id"]), {}).setdefault(
            str(record["latent_instance_id"]), []
        ).append(record)
    expected_clusters = EVALUATOR_CONFIGURATION["expected_cluster_count_per_family"]
    if set(family_clusters) != {
        "stochastic_cycle",
        "stochastic_line",
        "no_geometry",
        "stochastic_stratified",
    } or any(len(clusters) != expected_clusters for clusters in family_clusters.values()):
        raise ValueError("primary bootstrap family-cluster coverage mismatch")
    distributions = {endpoint: [] for endpoint in BOOTSTRAP_ENDPOINTS}
    seed = int(contract["bootstrap_seed"])
    for replicate_index in range(int(contract["resample_count"])):
        sampled: list[dict[str, Any]] = []
        for family_id, clusters in sorted(family_clusters.items()):
            cluster_ids = sorted(clusters)
            for draw_index in range(len(cluster_ids)):
                selected = _bootstrap_draw_index(
                    seed=seed,
                    replicate_index=replicate_index,
                    family_id=family_id,
                    draw_index=draw_index,
                    cluster_count=len(cluster_ids),
                )
                sampled.extend(clusters[cluster_ids[selected]])
        estimates = _point_estimates(sampled)
        for endpoint in BOOTSTRAP_ENDPOINTS:
            distributions[endpoint].append(estimates[endpoint])
    point = _point_estimates(records)
    lower_probability, upper_probability = [float(value) for value in contract["tail_probabilities"]]
    return {
        "method": contract["method"],
        "confidence_level": contract["confidence_level"],
        "tail_probabilities": contract["tail_probabilities"],
        "quantile_definition": contract["quantile_definition"],
        "randomness_id": EVALUATOR_CONFIGURATION["bootstrap_randomness"],
        "bootstrap_seed": seed,
        "resample_count": contract["resample_count"],
        "resampling_unit": contract["resampling_unit"],
        "stratification_field": contract["stratification_field"],
        "retain_matched_conditions_with_cluster": contract[
            "retain_matched_conditions_with_cluster"
        ],
        "family_cluster_counts": {
            family_id: len(clusters) for family_id, clusters in sorted(family_clusters.items())
        },
        "confidence_intervals": {
            endpoint: {
                "point_estimate": point[endpoint],
                "lower": round(_type7_quantile(distributions[endpoint], lower_probability), NUMERIC_ROUND_DIGITS),
                "upper": round(_type7_quantile(distributions[endpoint], upper_probability), NUMERIC_ROUND_DIGITS),
            }
            for endpoint in BOOTSTRAP_ENDPOINTS
        },
        "bootstrap_distribution_canonical_sha256": canonical_json_sha256(distributions),
        "raw_bootstrap_distribution_persisted": False,
        "replication_interval_included": False,
    }


def _base_bindings(
    *,
    preregistration: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> dict[str, Any]:
    return {
        "preregistration_binding": {
            "preregistration_spec_id": preregistration["preregistration_spec_id"],
            "canonical_sha256": canonical_json_sha256(preregistration),
        },
        "calibration_lock_binding": {
            "calibration_lock_id": calibration_lock["calibration_lock_id"],
            "canonical_sha256": canonical_json_sha256(calibration_lock),
        },
        "generator_binding": {
            "generator_implementation_id": GENERATOR_IMPLEMENTATION_ID,
            "generator_configuration_canonical_sha256": canonical_json_sha256(GENERATOR_CONFIGURATION),
            "evaluator_implementation_id": PRIMARY_EVALUATOR_IMPLEMENTATION_ID,
            "evaluator_configuration_canonical_sha256": canonical_json_sha256(EVALUATOR_CONFIGURATION),
        },
        "frozen_metric_parameters": {
            "selected_PS_v1_scale": calibration_lock["selected_PS_v1_scale"],
            "selected_PS_v1_threshold": calibration_lock["selected_PS_v1_threshold"],
            "scale_or_threshold_refit": False,
        },
    }


def _summary_id(summary: dict[str, Any]) -> str:
    identity = {key: value for key, value in summary.items() if key != "primary_evaluation_id"}
    return "known_geometry_v2_primary_evaluation_v1_" + canonical_json_sha256(identity)[:20]


def _failure_summary(
    *,
    preregistration: dict[str, Any],
    calibration_lock: dict[str, Any],
    failure_code: str,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema_version": PRIMARY_SUMMARY_SCHEMA_VERSION,
        "primary_evaluation_id": "",
        **_base_bindings(preregistration=preregistration, calibration_lock=calibration_lock),
        "evidence_class": PRIMARY_EVIDENCE_CLASS,
        "claim_classification": PRIMARY_CLAIM_CLASSIFICATION,
        "outcome_status": "FAIL_PRIMARY_EXECUTION",
        "execution_errors": [{"failure_code": failure_code}],
        "primary_support_digest": None,
        "nuisance_cell_summaries": [],
        "uncertainty_summary": None,
        "minimum_two_sided_class_margin": None,
        "exact_expected_decisions_passed": False,
        "primary_gate_passed": False,
        "replication_prerequisite_satisfied": False,
        "primary_execution_authorized": True,
        "executed_input_role": PRIMARY_ROLE,
        "executed_case_count": None,
        "executed_pair_observation_count": None,
        "primary_payloads_generated": True,
        "primary_measurements_executed": False,
        "primary_payloads_read": True,
        "replication_payloads_read": False,
        "v2_primary_evaluation_authorized": True,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "raw_payloads_persisted": False,
        "per_case_metric_rows_persisted": False,
        "scientific_claim_ready": False,
        "failure_preservation_required": True,
        "retry_under_same_preregistration_authorized": False,
        "next_step": "preserve_failure_and_stop_without_retry",
    }
    summary["primary_evaluation_id"] = _summary_id(summary)
    return summary


def _success_summary(
    records: Sequence[dict[str, Any]],
    *,
    preregistration: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> dict[str, Any]:
    threshold = float(calibration_lock["selected_PS_v1_threshold"])
    cells = _nuisance_cells(preregistration)
    records_by_cell = {
        cell["cell_id"]: [record for record in records if record["cell_id"] == cell["cell_id"]]
        for cell in cells
    }
    summaries = [
        _cell_summary(cell=cell, records=records_by_cell[cell["cell_id"]], threshold=threshold)
        for cell in cells
    ]
    minimum_margin = min(float(cell["minimum_two_sided_class_margin"]) for cell in summaries)
    exact = all(cell["exact_control_decisions_passed"] for cell in summaries)
    abstention = all(float(cell["out_of_library_abstention_rate"]) == 1.0 for cell in summaries)
    gate_passed = exact and abstention and minimum_margin > 0.0
    summary: dict[str, Any] = {
        "schema_version": PRIMARY_SUMMARY_SCHEMA_VERSION,
        "primary_evaluation_id": "",
        **_base_bindings(preregistration=preregistration, calibration_lock=calibration_lock),
        "evidence_class": PRIMARY_EVIDENCE_CLASS,
        "claim_classification": PRIMARY_CLAIM_CLASSIFICATION,
        "outcome_status": "PASS_PRIMARY_GATE" if gate_passed else "FAIL_PRIMARY_GATE",
        "execution_errors": [],
        "primary_support_digest": _support_digest(support_kind=PRIMARY_ROLE, records=records),
        "nuisance_cell_summaries": summaries,
        "uncertainty_summary": _bootstrap_summary(records, preregistration=preregistration),
        "minimum_two_sided_class_margin": minimum_margin,
        "exact_expected_decisions_passed": exact,
        "primary_gate_passed": gate_passed,
        "replication_prerequisite_satisfied": gate_passed,
        "primary_execution_authorized": True,
        "executed_input_role": PRIMARY_ROLE,
        "executed_case_count": len(records),
        "executed_pair_observation_count": sum(int(record["pair_count"]) for record in records),
        "primary_payloads_generated": True,
        "primary_measurements_executed": True,
        "primary_payloads_read": True,
        "replication_payloads_read": False,
        "v2_primary_evaluation_authorized": True,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "raw_payloads_persisted": False,
        "per_case_metric_rows_persisted": False,
        "scientific_claim_ready": False,
        "failure_preservation_required": True,
        "retry_under_same_preregistration_authorized": False,
        "next_step": "implement_guarded_v2_replication_evaluator_without_execution" if gate_passed else "preserve_failure_and_stop_without_retry",
    }
    summary["primary_evaluation_id"] = _summary_id(summary)
    return summary


def build_primary_evaluator_preflight(
    *,
    preregistration: dict[str, Any],
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    calibration_lock: dict[str, Any] | None = None,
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
        errors.extend(f"preregistration:{error}" for error in preregistration_validation["errors"])
    if canonical_json_sha256(preregistration) != V2_PREREGISTRATION_SPEC_CANONICAL_SHA256:
        errors.append("evaluator_preregistration_digest_mismatch")
    if not validate_formal_metric_protocol(formal_metric_protocol)["valid"]:
        errors.append("formal_metric_protocol_validation_failed")
    try:
        contract = _primary_contract(preregistration)
        support = contract["support"]
        if contract["required_authorization_flag"] != AUTHORIZATION_FLAG:
            errors.append("primary_authorization_flag_binding_mismatch")
        if contract["required_input"] != "valid_frozen_v2_calibration_lock":
            errors.append("primary_required_input_binding_mismatch")
        if contract["scale_or_threshold_refit"] != "forbidden":
            errors.append("primary_refit_policy_mismatch")
        if contract["result_package"]["exact_file_set"] != sorted(EXPECTED_PACKAGE_FILES):
            errors.append("primary_package_file_set_binding_mismatch")
        if tuple(support["condition_ids"]) != EXPECTED_CONDITION_IDS:
            errors.append("primary_condition_order_mismatch")
        if _cluster_indices(support["cluster_index_range"]) != list(range(16)):
            errors.append("primary_cluster_partition_mismatch")
        workload = support["workload"]
        if workload["case_count"] != EVALUATOR_CONFIGURATION["expected_case_count"]:
            errors.append("primary_case_count_binding_mismatch")
        if workload["pair_observation_count"] != EVALUATOR_CONFIGURATION["expected_pair_observation_count"]:
            errors.append("primary_pair_count_binding_mismatch")
        if sum(cell["case_count"] for cell in _nuisance_cells(preregistration)) != workload["case_count"]:
            errors.append("primary_nuisance_workload_mismatch")
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"primary_contract_binding_error:{type(error).__name__}")
    lock_bound = calibration_lock is not None
    lock_validation: dict[str, Any] | None = None
    if calibration_lock is not None:
        lock_validation = validate_calibration_lock(calibration_lock, preregistration=preregistration)
        if not lock_validation["valid"]:
            errors.extend(f"calibration_lock:{error}" for error in lock_validation["errors"])
        if calibration_lock.get("outcome_status") != "PASS_CALIBRATION_GATE" or calibration_lock.get("calibration_gate_passed") is not True:
            errors.append("passing_calibration_gate_required")
    ready = not errors
    return {
        "schema_version": PRIMARY_PREFLIGHT_SCHEMA_VERSION,
        "evidence_class": "PRIMARY_EVALUATOR_SOFTWARE_PREFLIGHT",
        "claim_classification": "evaluator_preflight_not_primary_replication_model_or_scientific_evidence",
        "valid": ready,
        "errors": sorted(set(errors)),
        "evaluator_implementation_id": PRIMARY_EVALUATOR_IMPLEMENTATION_ID,
        "evaluator_configuration_canonical_sha256": canonical_json_sha256(EVALUATOR_CONFIGURATION),
        "preregistration_spec_id": preregistration.get("preregistration_spec_id"),
        "preregistration_spec_canonical_sha256": canonical_json_sha256(preregistration),
        "calibration_lock_bound": lock_bound,
        "calibration_lock_id": calibration_lock.get("calibration_lock_id") if calibration_lock else None,
        "calibration_lock_canonical_sha256": canonical_json_sha256(calibration_lock) if calibration_lock else None,
        "primary_evaluator_software_ready": ready,
        "primary_execution_preconditions_satisfied": ready and lock_bound,
        "primary_execution_authorized": False,
        "execution_requires_explicit_authorization": True,
        "required_authorization_flag": AUTHORIZATION_FLAG,
        "primary_payloads_generated": False,
        "primary_measurements_executed": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_step": "explicit_user_authorization_for_v2_primary_evaluation" if ready and lock_bound else "bind_valid_passing_v2_calibration_package",
    }


def execute_v2_primary_evaluation(
    *,
    preregistration: dict[str, Any],
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    calibration_lock: dict[str, Any],
    authorize_v2_primary_evaluation: bool,
) -> dict[str, Any]:
    if authorize_v2_primary_evaluation is not True:
        raise ValueError("PRIMARY_EVALUATION requires explicit v2 execution authorization")
    preflight = build_primary_evaluator_preflight(
        preregistration=preregistration,
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
        calibration_lock=calibration_lock,
    )
    if not preflight["valid"]:
        raise ValueError("primary evaluator preflight failed: " + ", ".join(preflight["errors"]))
    try:
        records = _score_primary_support(
            preregistration=preregistration,
            protocol=v1_protocol,
            analysis_spec=v1_analysis_spec,
            calibration_lock=calibration_lock,
        )
        _assert_primary_coverage(records, preregistration=preregistration)
        return _success_summary(records, preregistration=preregistration, calibration_lock=calibration_lock)
    except (ArithmeticError, KeyError, TypeError, ValueError) as error:
        return _failure_summary(
            preregistration=preregistration,
            calibration_lock=calibration_lock,
            failure_code=f"primary_evaluation_execution_error:{type(error).__name__}",
        )


def _validate_uncertainty_summary(
    value: object,
    *,
    preregistration: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if not isinstance(value, dict):
        return ["invalid_primary_uncertainty_summary"]
    contract = _primary_contract(preregistration)["uncertainty"]
    for field in (
        "method",
        "confidence_level",
        "tail_probabilities",
        "quantile_definition",
        "bootstrap_seed",
        "resample_count",
        "resampling_unit",
        "stratification_field",
        "retain_matched_conditions_with_cluster",
    ):
        if value.get(field) != contract[field]:
            errors.append(f"primary_uncertainty_{field}_mismatch")
    if value.get("randomness_id") != EVALUATOR_CONFIGURATION["bootstrap_randomness"]:
        errors.append("primary_uncertainty_randomness_mismatch")
    expected_counts = {
        "no_geometry": 16,
        "stochastic_cycle": 16,
        "stochastic_line": 16,
        "stochastic_stratified": 16,
    }
    if value.get("family_cluster_counts") != expected_counts:
        errors.append("primary_uncertainty_cluster_counts_mismatch")
    intervals = value.get("confidence_intervals")
    if not isinstance(intervals, dict) or set(intervals) != set(BOOTSTRAP_ENDPOINTS):
        errors.append("primary_uncertainty_endpoint_mismatch")
    else:
        for endpoint, interval in intervals.items():
            try:
                point = _finite_number(interval["point_estimate"], field=f"{endpoint}.point")
                lower = _finite_number(interval["lower"], field=f"{endpoint}.lower")
                upper = _finite_number(interval["upper"], field=f"{endpoint}.upper")
                if not 0.0 <= lower <= point <= upper <= 1.0:
                    errors.append(f"primary_uncertainty_{endpoint}_bounds_invalid")
            except (KeyError, TypeError, ValueError):
                errors.append(f"primary_uncertainty_{endpoint}_invalid")
    digest = value.get("bootstrap_distribution_canonical_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        errors.append("invalid_primary_bootstrap_distribution_digest")
    if value.get("raw_bootstrap_distribution_persisted") is not False or value.get("replication_interval_included") is not False:
        errors.append("primary_uncertainty_persistence_or_scope_violation")
    return errors


def validate_primary_summary(
    summary: dict[str, Any],
    *,
    preregistration: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    lock_validation = validate_calibration_lock(
        calibration_lock,
        preregistration=preregistration,
    )
    if not lock_validation["valid"]:
        errors.extend(
            f"calibration_lock:{error}" for error in lock_validation["errors"]
        )
    if (
        calibration_lock.get("outcome_status") != "PASS_CALIBRATION_GATE"
        or calibration_lock.get("calibration_gate_passed") is not True
    ):
        errors.append("passing_calibration_gate_required")
    if summary.get("schema_version") != PRIMARY_SUMMARY_SCHEMA_VERSION:
        errors.append("invalid_primary_summary_schema_version")
    if summary.get("evidence_class") != PRIMARY_EVIDENCE_CLASS or summary.get("claim_classification") != PRIMARY_CLAIM_CLASSIFICATION:
        errors.append("invalid_primary_summary_evidence_or_claim_class")
    expected_bindings = _base_bindings(preregistration=preregistration, calibration_lock=calibration_lock)
    for field, expected in expected_bindings.items():
        if summary.get(field) != expected:
            errors.append(f"primary_summary_{field}_mismatch")
    expected_id = _summary_id(summary)
    if summary.get("primary_evaluation_id") != expected_id:
        errors.append("primary_evaluation_id_mismatch")
    prohibited = sorted(PROHIBITED_SUMMARY_FIELDS.intersection(_iter_field_names(summary)))
    if prohibited:
        errors.append("primary_summary_contains_raw_or_per_case_fields")
    false_fields = (
        "replication_payloads_read",
        "v2_replication_authorized",
        "model_inference_used",
        "raw_payloads_persisted",
        "per_case_metric_rows_persisted",
        "scientific_claim_ready",
        "retry_under_same_preregistration_authorized",
    )
    true_fields = (
        "primary_execution_authorized",
        "primary_payloads_generated",
        "primary_payloads_read",
        "v2_primary_evaluation_authorized",
        "failure_preservation_required",
    )
    if any(summary.get(field) is not False for field in false_fields) or any(summary.get(field) is not True for field in true_fields):
        errors.append("primary_summary_boundary_flag_mismatch")
    if summary.get("executed_input_role") != PRIMARY_ROLE:
        errors.append("primary_summary_input_role_mismatch")
    outcome = summary.get("outcome_status")
    cells = summary.get("nuisance_cell_summaries")
    if outcome == "FAIL_PRIMARY_EXECUTION":
        failure_shape = (
            isinstance(summary.get("execution_errors"), list)
            and len(summary["execution_errors"]) == 1
            and summary.get("primary_support_digest") is None
            and cells == []
            and summary.get("uncertainty_summary") is None
            and summary.get("minimum_two_sided_class_margin") is None
            and summary.get("primary_measurements_executed") is False
            and summary.get("primary_gate_passed") is False
            and summary.get("replication_prerequisite_satisfied") is False
        )
        if not failure_shape:
            errors.append("primary_execution_failure_shape_mismatch")
    elif outcome in {"PASS_PRIMARY_GATE", "FAIL_PRIMARY_GATE"}:
        if summary.get("execution_errors") != [] or summary.get("primary_measurements_executed") is not True:
            errors.append("primary_completed_execution_shape_mismatch")
        if summary.get("executed_case_count") != EVALUATOR_CONFIGURATION["expected_case_count"] or summary.get("executed_pair_observation_count") != EVALUATOR_CONFIGURATION["expected_pair_observation_count"]:
            errors.append("primary_execution_workload_mismatch")
        digest = summary.get("primary_support_digest")
        if not isinstance(digest, str) or len(digest) != 64:
            errors.append("invalid_primary_support_digest")
        expected_cells = _nuisance_cells(preregistration)
        if not isinstance(cells, list) or len(cells) != len(expected_cells):
            errors.append("primary_nuisance_cell_count_mismatch")
        else:
            try:
                if [cell.get("cell_id") for cell in cells] != [cell["cell_id"] for cell in expected_cells]:
                    errors.append("primary_nuisance_cell_order_mismatch")
                expected_counts = {"PRESERVE": 32, "REJECT": 48, "ABSTAIN": 16}
                for cell, expected_cell in zip(cells, expected_cells):
                    if (
                        cell.get("observation_noise_amplitude")
                        != expected_cell["observation_noise_amplitude"]
                        or cell.get("missing_point_count")
                        != expected_cell["missing_point_count"]
                        or cell.get("primary_case_count")
                        != expected_cell["case_count"]
                        or cell.get("primary_pair_observation_count")
                        != expected_cell["pair_observation_count"]
                    ):
                        errors.append("primary_cell_workload_or_nuisance_mismatch")
                    if cell.get("expected_decision_counts") != expected_counts:
                        errors.append("primary_expected_decision_counts_mismatch")
                    actual_counts = cell.get("actual_decision_counts")
                    if (
                        not isinstance(actual_counts, dict)
                        or set(actual_counts) != set(expected_counts)
                        or any(
                            isinstance(value, bool)
                            or not isinstance(value, int)
                            or value < 0
                            for value in actual_counts.values()
                        )
                        or sum(actual_counts.values()) != expected_cell["case_count"]
                    ):
                        errors.append("invalid_primary_actual_decision_counts")
                    matched = cell.get("matched_decision_count")
                    if (
                        isinstance(matched, bool)
                        or not isinstance(matched, int)
                        or not 0 <= matched <= expected_cell["case_count"]
                    ):
                        errors.append("invalid_primary_matched_decision_count")
                    minimum_preserve = _finite_number(
                        cell["minimum_preserve_score"],
                        field="minimum_preserve_score",
                    )
                    maximum_reject = _finite_number(
                        cell["maximum_reject_score"],
                        field="maximum_reject_score",
                    )
                    threshold = _finite_number(
                        calibration_lock["selected_PS_v1_threshold"],
                        field="selected_PS_v1_threshold",
                    )
                    preserve_margin = _finite_number(
                        cell["preserve_margin"], field="preserve_margin"
                    )
                    reject_margin = _finite_number(
                        cell["reject_margin"], field="reject_margin"
                    )
                    minimum_margin = _finite_number(
                        cell["minimum_two_sided_class_margin"],
                        field="minimum_two_sided_class_margin",
                    )
                    if (
                        preserve_margin != minimum_preserve - threshold
                        or reject_margin != threshold - maximum_reject
                        or minimum_margin != min(preserve_margin, reject_margin)
                    ):
                        errors.append("primary_cell_margin_recomputation_mismatch")
                    preserve_recall = _finite_number(
                        cell["preserve_recall"], field="preserve_recall"
                    )
                    reject_recall = _finite_number(
                        cell["reject_recall"], field="reject_recall"
                    )
                    balanced_accuracy = _finite_number(
                        cell["balanced_accuracy"], field="balanced_accuracy"
                    )
                    abstention_rate = _finite_number(
                        cell["out_of_library_abstention_rate"],
                        field="out_of_library_abstention_rate",
                    )
                    if (
                        any(
                            not 0.0 <= value <= 1.0
                            for value in (
                                preserve_recall,
                                reject_recall,
                                balanced_accuracy,
                                abstention_rate,
                            )
                        )
                        or balanced_accuracy
                        != (preserve_recall + reject_recall) / 2.0
                    ):
                        errors.append("invalid_primary_cell_rates")
                    cell_exact = cell.get("exact_control_decisions_passed") is True
                    if cell_exact and (
                        matched != expected_cell["case_count"]
                        or actual_counts != expected_counts
                        or preserve_recall != 1.0
                        or reject_recall != 1.0
                        or abstention_rate != 1.0
                    ):
                        errors.append("primary_cell_exact_decision_flag_mismatch")
                    if not cell_exact and matched == expected_cell["case_count"]:
                        errors.append("primary_cell_exact_decision_flag_mismatch")
                    family_margins = cell.get("family_specific_minimum_margins")
                    if (
                        not isinstance(family_margins, list)
                        or [item.get("family_id") for item in family_margins]
                        != ["stochastic_cycle", "stochastic_line"]
                    ):
                        errors.append("invalid_primary_family_margin_summary")
                    else:
                        for item in family_margins:
                            _finite_number(
                                item["minimum_two_sided_class_margin"],
                                field="family_minimum_margin",
                            )
                margins = [_finite_number(cell["minimum_two_sided_class_margin"], field="minimum_margin") for cell in cells]
                minimum_margin = min(margins)
                exact = all(cell.get("exact_control_decisions_passed") is True for cell in cells)
                abstention = all(float(cell["out_of_library_abstention_rate"]) == 1.0 for cell in cells)
                gate_passed = exact and abstention and minimum_margin > 0.0
                if summary.get("minimum_two_sided_class_margin") != minimum_margin:
                    errors.append("primary_minimum_margin_mismatch")
                if summary.get("exact_expected_decisions_passed") is not exact:
                    errors.append("primary_exact_decision_aggregate_mismatch")
                if summary.get("primary_gate_passed") is not gate_passed or summary.get("replication_prerequisite_satisfied") is not gate_passed:
                    errors.append("primary_gate_aggregate_mismatch")
                if outcome != ("PASS_PRIMARY_GATE" if gate_passed else "FAIL_PRIMARY_GATE"):
                    errors.append("primary_outcome_mismatch")
            except (KeyError, TypeError, ValueError):
                errors.append("invalid_primary_nuisance_cell_summary")
        uncertainty = summary.get("uncertainty_summary")
        errors.extend(
            _validate_uncertainty_summary(
                uncertainty,
                preregistration=preregistration,
            )
        )
        if isinstance(cells, list) and cells and isinstance(uncertainty, dict):
            intervals = uncertainty.get("confidence_intervals")
            if isinstance(intervals, dict):
                expected_points = {
                    "preserve_recall": round(
                        sum(float(cell["preserve_recall"]) for cell in cells)
                        / len(cells),
                        NUMERIC_ROUND_DIGITS,
                    ),
                    "reject_recall": round(
                        sum(float(cell["reject_recall"]) for cell in cells)
                        / len(cells),
                        NUMERIC_ROUND_DIGITS,
                    ),
                    "balanced_accuracy": round(
                        sum(float(cell["balanced_accuracy"]) for cell in cells)
                        / len(cells),
                        NUMERIC_ROUND_DIGITS,
                    ),
                    "out_of_library_abstention_rate": round(
                        sum(
                            float(cell["out_of_library_abstention_rate"])
                            for cell in cells
                        )
                        / len(cells),
                        NUMERIC_ROUND_DIGITS,
                    ),
                }
                for endpoint, expected_point in expected_points.items():
                    if (
                        not isinstance(intervals.get(endpoint), dict)
                        or intervals[endpoint].get("point_estimate")
                        != expected_point
                    ):
                        errors.append(
                            "primary_uncertainty_point_estimate_mismatch"
                        )
    else:
        errors.append("invalid_primary_outcome_status")
    return {
        "schema_version": PRIMARY_SUMMARY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRIMARY_EVALUATION_PACKAGE_SOFTWARE_CHECK",
        "claim_classification": "primary_summary_validation_not_replication_model_or_scientific_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "primary_evaluation_id": summary.get("primary_evaluation_id"),
        "primary_evaluation_canonical_sha256": canonical_json_sha256(summary),
        "outcome_status": outcome,
        "primary_gate_passed": summary.get("primary_gate_passed"),
        "primary_payloads_recomputed": False,
        "replication_payloads_read": False,
        "scientific_claim_ready": False,
    }


def build_package_manifest(summary_path: Path, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": PRIMARY_PACKAGE_MANIFEST_SCHEMA_VERSION,
        "evidence_class": PRIMARY_EVIDENCE_CLASS,
        "claim_classification": PRIMARY_CLAIM_CLASSIFICATION,
        "primary_evaluation_id": summary["primary_evaluation_id"],
        "primary_evaluation_canonical_sha256": canonical_json_sha256(summary),
        "preregistration_binding": summary["preregistration_binding"],
        "calibration_lock_binding": summary["calibration_lock_binding"],
        "exact_file_set": sorted(EXPECTED_PACKAGE_FILES),
        "files": [{"path": SUMMARY_FILENAME, "sha256": _sha256_file(summary_path)}],
        "outcome_status": summary["outcome_status"],
        "failure_preservation_required": True,
        "raw_payloads_persisted": False,
        "per_case_metric_rows_persisted": False,
        "replication_payloads_read": False,
        "scientific_claim_ready": False,
    }


def _validate_output_dir(*, output_dir: Path, repo_root: Path) -> Path:
    declared = output_dir.expanduser()
    if declared.is_symlink():
        raise ValueError("primary output directory must not be a symlink")
    resolved = declared.resolve()
    assert_path_outside_repo(resolved, repo_root.resolve())
    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError("primary output path must be a directory")
        if any(resolved.iterdir()):
            raise ValueError("primary output directory must be absent or empty")
    else:
        resolved.mkdir(parents=True)
    return resolved


def write_primary_package(
    *,
    preregistration: dict[str, Any],
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    calibration_lock: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
    authorize_v2_primary_evaluation: bool,
) -> dict[str, str]:
    if authorize_v2_primary_evaluation is not True:
        raise ValueError("PRIMARY_EVALUATION requires explicit v2 execution authorization")
    preflight = build_primary_evaluator_preflight(
        preregistration=preregistration,
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
        calibration_lock=calibration_lock,
    )
    if not preflight["valid"]:
        raise ValueError("primary evaluator preflight failed: " + ", ".join(preflight["errors"]))
    resolved = _validate_output_dir(output_dir=output_dir, repo_root=repo_root)
    summary = execute_v2_primary_evaluation(
        preregistration=preregistration,
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
        calibration_lock=calibration_lock,
        authorize_v2_primary_evaluation=True,
    )
    validation = validate_primary_summary(summary, preregistration=preregistration, calibration_lock=calibration_lock)
    if not validation["valid"]:
        raise ValueError("primary summary validation failed: " + ", ".join(validation["errors"]))
    summary_path = resolved / SUMMARY_FILENAME
    write_json_object(summary_path, summary)
    manifest_path = resolved / MANIFEST_FILENAME
    write_json_object(manifest_path, build_package_manifest(summary_path, summary))
    return {"report_dir": str(resolved), "summary": str(summary_path), "manifest": str(manifest_path)}


def validate_primary_package(
    report_dir: Path,
    *,
    repo_root: Path,
    preregistration: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    declared = report_dir.expanduser()
    resolved = declared.resolve()
    try:
        assert_path_outside_repo(resolved, repo_root.resolve())
    except RuntimeError:
        errors.append("report_dir_must_be_outside_repo")
    if declared.is_symlink() or not resolved.is_dir():
        errors.append("report_dir_missing_or_symlinked")
    elif any(path.is_symlink() for path in resolved.rglob("*")):
        errors.append("package_contains_symlink")
    actual_files = {path.name for path in resolved.iterdir() if path.is_file()} if resolved.is_dir() else set()
    actual_dirs = [path for path in resolved.iterdir() if path.is_dir()] if resolved.is_dir() else []
    if actual_files != EXPECTED_PACKAGE_FILES or actual_dirs:
        errors.append("package_file_set_mismatch")
    summary: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            summary = load_json_object(resolved / SUMMARY_FILENAME)
            manifest = load_json_object(resolved / MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"package_json_load_error:{type(error).__name__}")
    summary_validation = validate_primary_summary(summary, preregistration=preregistration, calibration_lock=calibration_lock) if summary else {"valid": False, "errors": ["missing_primary_summary"]}
    if not summary_validation["valid"]:
        errors.extend(f"summary:{error}" for error in summary_validation["errors"])
    if manifest:
        if manifest.get("schema_version") != PRIMARY_PACKAGE_MANIFEST_SCHEMA_VERSION:
            errors.append("invalid_package_manifest_schema_version")
        if manifest.get("exact_file_set") != sorted(EXPECTED_PACKAGE_FILES):
            errors.append("manifest_exact_file_set_mismatch")
        expected_manifest = build_package_manifest(resolved / SUMMARY_FILENAME, summary)
        if canonical_json_sha256(manifest) != canonical_json_sha256(expected_manifest):
            errors.append("package_manifest_does_not_match_summary")
    return {
        "schema_version": PRIMARY_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRIMARY_EVALUATION_PACKAGE_CHECK",
        "claim_classification": "primary_package_validation_not_replication_model_or_scientific_evidence",
        "report_dir": str(resolved),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "primary_evaluation_id": summary.get("primary_evaluation_id"),
        "primary_evaluation_canonical_sha256": canonical_json_sha256(summary) if summary else None,
        "outcome_status": summary.get("outcome_status"),
        "primary_gate_passed": summary.get("primary_gate_passed"),
        "primary_payloads_recomputed": False,
        "replication_payloads_read": False,
        "scientific_claim_ready": False,
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _load_contracts(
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


def _load_calibration_package(
    package_dir: Path,
    *,
    repo_root: Path,
    preregistration: dict[str, Any],
) -> dict[str, Any]:
    validation = validate_calibration_package(package_dir, repo_root=repo_root, preregistration=preregistration)
    if not validation["valid"]:
        raise ValueError("calibration package validation failed: " + ", ".join(validation["errors"]))
    return load_json_object(package_dir.resolve() / CALIBRATION_LOCK_FILENAME)


def _add_contract_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--preregistration", type=Path, default=V2_PREREGISTRATION_SPEC_PATH)
    parser.add_argument("--redesign-spec", type=Path, default=V2_REDESIGN_SPEC_PATH)
    parser.add_argument("--v1-protocol", type=Path, default=V1_PROTOCOL_PATH)
    parser.add_argument("--v1-analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)
    parser.add_argument("--formal-metric-protocol", type=Path, default=FORMAL_METRIC_PROTOCOL_PATH)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Execute the explicitly authorized one-shot Stage 2F5 v2 primary evaluation.")
    _add_contract_arguments(parser)
    parser.add_argument("--calibration-package-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        preregistration, redesign, protocol, analysis, formal = _load_contracts(
            repo_root=repo_root,
            preregistration_path=args.preregistration,
            redesign_spec_path=args.redesign_spec,
            v1_protocol_path=args.v1_protocol,
            v1_analysis_spec_path=args.v1_analysis_spec,
            formal_metric_protocol_path=args.formal_metric_protocol,
        )
        lock = _load_calibration_package(args.calibration_package_dir, repo_root=repo_root, preregistration=preregistration)
        paths = write_primary_package(
            preregistration=preregistration,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
            calibration_lock=lock,
            output_dir=args.output_dir,
            repo_root=repo_root,
            authorize_v2_primary_evaluation=args.authorize_v2_primary_evaluation,
        )
        validation = validate_primary_package(Path(paths["report_dir"]), repo_root=repo_root, preregistration=preregistration, calibration_lock=lock)
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        emit_validation_result(
            {
                "schema_version": "sno.known_geometry_v2_primary_evaluation_write.v1",
                "valid": False,
                "errors": [f"primary_evaluation_error:{type(error).__name__}:{error}"],
                "primary_execution_authorized": False,
                "primary_payloads_generated": False,
                "primary_measurements_executed": False,
                "primary_payloads_read": False,
                "replication_payloads_read": False,
                "scientific_claim_ready": False,
            }
        )
        return
    emit_validation_result(
        {
            "schema_version": "sno.known_geometry_v2_primary_evaluation_write.v1",
            "valid": validation["valid"],
            "errors": validation["errors"],
            "paths": paths,
            "outcome_status": validation["outcome_status"],
            "validation": validation,
            "replication_payloads_read": False,
            "scientific_claim_ready": False,
        }
    )


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preflight the Stage 2F5 evaluator without primary support access, or validate an existing aggregate package without recomputation.")
    _add_contract_arguments(parser)
    parser.add_argument("--calibration-package-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        preregistration, redesign, protocol, analysis, formal = _load_contracts(
            repo_root=repo_root,
            preregistration_path=args.preregistration,
            redesign_spec_path=args.redesign_spec,
            v1_protocol_path=args.v1_protocol,
            v1_analysis_spec_path=args.v1_analysis_spec,
            formal_metric_protocol_path=args.formal_metric_protocol,
        )
        lock = _load_calibration_package(args.calibration_package_dir, repo_root=repo_root, preregistration=preregistration) if args.calibration_package_dir else None
        if args.report_dir is not None and lock is None:
            raise ValueError("--report-dir requires --calibration-package-dir")
        validation = (
            build_primary_evaluator_preflight(
                preregistration=preregistration,
                redesign_spec=redesign,
                v1_protocol=protocol,
                v1_analysis_spec=analysis,
                formal_metric_protocol=formal,
                calibration_lock=lock,
            )
            if args.report_dir is None
            else validate_primary_package(args.report_dir, repo_root=repo_root, preregistration=preregistration, calibration_lock=lock)
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": PRIMARY_PREFLIGHT_SCHEMA_VERSION,
            "evidence_class": "PRIMARY_EVALUATOR_SOFTWARE_PREFLIGHT",
            "claim_classification": "evaluator_preflight_not_primary_replication_model_or_scientific_evidence",
            "valid": False,
            "errors": [f"primary_evaluator_input_error:{type(error).__name__}:{error}"],
            "primary_execution_authorized": False,
            "primary_payloads_generated": False,
            "primary_measurements_executed": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
