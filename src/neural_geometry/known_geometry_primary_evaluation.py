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
    formal_projection_shadow,
    validate_formal_metric_protocol,
)
from neural_geometry.known_geometry_analysis_spec import (
    ANALYSIS_SPEC_PATH,
    FORMAL_METRIC_PROTOCOL_PATH,
    KNOWN_GEOMETRY_PROTOCOL_PATH,
    validate_known_geometry_analysis_spec,
)
from neural_geometry.known_geometry_calibration_lock import (
    PROHIBITED_PERSISTED_FIELDS,
    build_known_geometry_calibration_lock,
    known_geometry_case_vectors,
    validate_known_geometry_calibration_lock,
)
from neural_geometry.known_geometry_generator import (
    build_generator_validation_report,
    validate_generator_validation_report,
)


PRIMARY_EVALUATION_SCHEMA_VERSION = "sno.known_geometry_primary_evaluation.v1"
PRIMARY_EVALUATION_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_primary_evaluation_validation.v1"
)
PRIMARY_EVALUATOR_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_primary_evaluator_validation.v1"
)
PRIMARY_EVALUATION_PACKAGE_MANIFEST_SCHEMA_VERSION = (
    "sno.known_geometry_primary_evaluation_package_manifest.v1"
)
PRIMARY_EVALUATION_PACKAGE_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_primary_evaluation_package_validation.v1"
)
PRIMARY_EVALUATION_EVIDENCE_CLASS = "HELD_OUT_SYNTHETIC_KNOWN_GEOMETRY_EVALUATION"
PRIMARY_EVALUATION_CLAIM_CLASSIFICATION = (
    "held_out_synthetic_primary_evaluation_not_replication_or_model_evidence"
)
REPORT_FILENAME = "primary_evaluation.json"
MANIFEST_FILENAME = "report_package_manifest.json"
EXPECTED_PACKAGE_FILES = {REPORT_FILENAME, MANIFEST_FILENAME}
PRIMARY_SPLIT_ROLE = "PRIMARY_EVALUATION"
NONHELDOUT_VALIDATION_ROLE = "METRIC_TRAINING"
LATENT_INDICES = (0, 1)

PRIMARY_EVALUATOR_CONFIGURATION: dict[str, Any] = {
    "evaluator_implementation_id": "known_geometry_primary_evaluator_v1",
    "primary_split_role": PRIMARY_SPLIT_ROLE,
    "nonheldout_validation_role": NONHELDOUT_VALIDATION_ROLE,
    "latent_indices": list(LATENT_INDICES),
    "primary_observer_id": "observed_pairwise_distance",
    "primary_metric_id": "PS_v1",
    "companion_audit_metric_id": "PSE_v1",
    "decision_rule": "PRESERVE_if_PS_v1_greater_than_or_equal_to_frozen_threshold_else_REJECT",
    "out_of_library_rule": "ABSTAIN_before_threshold_application",
    "bootstrap_randomness": "sha256_counter_modulo_v1",
    "bootstrap_quantile": "Hyndman_Fan_type_7_linear_interpolation",
    "primary_payload_recomputation_during_validation": False,
    "replication_access": "forbidden",
}

PRIMARY_PROHIBITED_PERSISTED_FIELDS = PROHIBITED_PERSISTED_FIELDS.union(
    {
        "calibration_metric_records",
        "candidate_objective_table",
        "replication_metric_records",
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


def _canonical_json_value_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _finite_number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field} must be finite")
    return numeric


def _condition_map(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(condition["condition_id"]): condition
        for condition in protocol.get("conditions", [])
        if isinstance(condition, dict) and condition.get("condition_id")
    }


def _role_map(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    split_policy = protocol.get("split_policy", {})
    roles = split_policy.get("roles", []) if isinstance(split_policy, dict) else []
    return {
        str(role["role"]): role
        for role in roles
        if isinstance(role, dict) and role.get("role")
    }


def _validate_upstream(
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> None:
    formal_result = validate_formal_metric_protocol(formal_metric_protocol)
    if not formal_result["valid"]:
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
    lock_result = validate_known_geometry_calibration_lock(
        calibration_lock,
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
    )
    if not lock_result["valid"]:
        raise ValueError(
            "calibration lock validation failed: " + ", ".join(lock_result["errors"])
        )


def _decision(*, ps_value: float, control_role: str, threshold: float) -> str:
    if control_role == "OUT_OF_LIBRARY":
        return "ABSTAIN"
    return "PRESERVE" if ps_value >= threshold else "REJECT"


def _metric_calculation_sha256(record: dict[str, Any], *, scale: float) -> str:
    return canonical_json_sha256(
        {
            "support_case_canonical_sha256": record[
                "support_case_canonical_sha256"
            ],
            "primary_metric_id": "PS_v1",
            "companion_audit_metric_id": "PSE_v1",
            "selected_PS_v1_scale": scale,
            "PS_v1": record["PS_v1"],
            "PSE_v1": record["PSE_v1"],
        }
    )


def score_known_geometry_support(
    *,
    protocol: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
    split_role: str,
    primary_execution_authorized: bool = False,
) -> list[dict[str, Any]]:
    if split_role not in {NONHELDOUT_VALIDATION_ROLE, PRIMARY_SPLIT_ROLE}:
        raise ValueError("Stage 2E scorer forbids calibration and replication support")
    if split_role == PRIMARY_SPLIT_ROLE and primary_execution_authorized is not True:
        raise ValueError("PRIMARY_EVALUATION requires explicit one-shot authorization")
    roles = _role_map(protocol)
    if split_role not in roles:
        raise ValueError(f"unknown split role: {split_role}")
    role = roles[split_role]
    if bool(role.get("scale_selection_authorized")) or bool(
        role.get("threshold_selection_authorized")
    ):
        raise ValueError("evaluation support must not authorize scale or threshold fitting")
    if split_role == PRIMARY_SPLIT_ROLE and (
        role.get("allowed_use")
        != "evaluate_once_against_frozen_calibration_lock_only"
        or role.get("post_calibration_lock_evaluation_eligible") is not True
    ):
        raise ValueError("PRIMARY_EVALUATION role policy drift")

    scale = _finite_number(
        calibration_lock.get("selected_PS_v1_scale"),
        field="selected_PS_v1_scale",
    )
    threshold = _finite_number(
        calibration_lock.get("selected_PS_v1_threshold"),
        field="selected_PS_v1_threshold",
    )
    numeric_digits = int(
        analysis_spec["observer_and_metric_policy"]["locked_numeric_round_digits"]
    )
    conditions = _condition_map(protocol)
    records: list[dict[str, Any]] = []
    for condition_id in sorted(conditions):
        condition = conditions[condition_id]
        for latent_index in LATENT_INDICES:
            expected, observed, binding = known_geometry_case_vectors(
                protocol=protocol,
                analysis_spec=analysis_spec,
                split_role=split_role,
                condition_id=condition_id,
                latent_index=latent_index,
            )
            metric = formal_projection_shadow(
                expected,
                observed,
                scale_fit=scale,
            )
            ps_value = round(float(metric["ps"]), numeric_digits)
            pse_value = round(float(metric["pse"]), numeric_digits)
            actual_decision = _decision(
                ps_value=ps_value,
                control_role=str(condition["role"]),
                threshold=threshold,
            )
            record = {
                **binding,
                "matched_control_group_id": condition.get(
                    "matched_control_group_id"
                ),
                "metric_id": "PS_v1",
                "metric_direction": "higher_is_better",
                "PS_v1": ps_value,
                "PSE_v1": pse_value,
                "actual_decision": actual_decision,
                "decision_match": actual_decision == condition["expected_decision"],
            }
            record["metric_calculation_canonical_sha256"] = (
                _metric_calculation_sha256(record, scale=scale)
            )
            records.append(record)
    return records


def _assert_record_coverage(
    records: Sequence[dict[str, Any]],
    *,
    protocol: dict[str, Any],
    split_role: str,
    calibration_lock: dict[str, Any],
) -> None:
    conditions = _condition_map(protocol)
    expected_keys = {
        (condition_id, latent_index)
        for condition_id in conditions
        for latent_index in LATENT_INDICES
    }
    actual_keys = [
        (str(record.get("condition_id")), record.get("latent_index"))
        for record in records
    ]
    if len(actual_keys) != len(set(actual_keys)) or set(actual_keys) != expected_keys:
        raise ValueError("evaluation records must cover each condition and latent index exactly once")
    threshold = _finite_number(
        calibration_lock.get("selected_PS_v1_threshold"),
        field="selected_PS_v1_threshold",
    )
    scale = _finite_number(
        calibration_lock.get("selected_PS_v1_scale"),
        field="selected_PS_v1_scale",
    )
    role_prefix = split_role.lower()
    expected_latent_prefix = str(_role_map(protocol)[split_role]["latent_instance_id_prefix"])
    for record in records:
        condition_id = str(record["condition_id"])
        condition = conditions[condition_id]
        if record.get("split_role") != split_role:
            raise ValueError("evaluation record split role mismatch")
        if not str(record.get("latent_instance_id", "")).startswith(
            expected_latent_prefix + "_"
        ):
            raise ValueError("evaluation latent instance prefix mismatch")
        if record.get("family_id") != condition["family_id"]:
            raise ValueError("evaluation family metadata mismatch")
        if record.get("control_role") != condition["role"]:
            raise ValueError("evaluation control-role metadata mismatch")
        if record.get("expected_decision") != condition["expected_decision"]:
            raise ValueError("evaluation expected-decision metadata mismatch")
        if record.get("matched_control_group_id") != condition.get(
            "matched_control_group_id"
        ):
            raise ValueError("evaluation matched-control metadata mismatch")
        case_sha256 = str(record.get("support_case_canonical_sha256", ""))
        expected_case_id = f"known_geometry_{role_prefix}_case_v1_{case_sha256[:20]}"
        if record.get("support_case_id") != expected_case_id:
            raise ValueError("evaluation support-case identity mismatch")
        if record.get("pair_count") != 91:
            raise ValueError("each evaluation case must bind exactly 91 unordered pairs")
        ps_value = _finite_number(record.get("PS_v1"), field="PS_v1")
        pse_value = _finite_number(record.get("PSE_v1"), field="PSE_v1")
        if ps_value < 0.0 or ps_value > 1.0 or pse_value < 0.0:
            raise ValueError("evaluation metric is outside its formal range")
        expected_ps = round(1.0 - min(1.0, max(0.0, pse_value)), 12)
        if ps_value != expected_ps:
            raise ValueError("PS_v1 and PSE_v1 are inconsistent")
        actual_decision = _decision(
            ps_value=ps_value,
            control_role=str(record["control_role"]),
            threshold=threshold,
        )
        if record.get("actual_decision") != actual_decision:
            raise ValueError("evaluation decision does not use the frozen threshold")
        if record.get("decision_match") is not (
            actual_decision == record["expected_decision"]
        ):
            raise ValueError("evaluation decision-match flag is inconsistent")
        if record.get("metric_calculation_canonical_sha256") != (
            _metric_calculation_sha256(record, scale=scale)
        ):
            raise ValueError("evaluation metric calculation binding mismatch")


def calculate_point_estimates(
    records: Sequence[dict[str, Any]],
) -> dict[str, float]:
    preserving = [
        record for record in records if record["expected_decision"] == "PRESERVE"
    ]
    rejecting = [
        record for record in records if record["expected_decision"] == "REJECT"
    ]
    out_of_library = [
        record for record in records if record["expected_decision"] == "ABSTAIN"
    ]
    if not preserving or not rejecting or not out_of_library:
        raise ValueError("evaluation support is missing a required decision class")
    preserve_recall = sum(
        record["actual_decision"] == "PRESERVE" for record in preserving
    ) / len(preserving)
    reject_recall = sum(
        record["actual_decision"] == "REJECT" for record in rejecting
    ) / len(rejecting)
    abstention_rate = sum(
        record["actual_decision"] == "ABSTAIN" for record in out_of_library
    ) / len(out_of_library)
    return {
        "preserve_recall": round(preserve_recall, 12),
        "reject_recall": round(reject_recall, 12),
        "balanced_accuracy": round((preserve_recall + reject_recall) / 2.0, 12),
        "out_of_library_abstention_rate": round(abstention_rate, 12),
    }


def _type7_quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile requires at least one value")
    if probability < 0.0 or probability > 1.0:
        raise ValueError("quantile probability must be in [0, 1]")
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
    integer = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")
    return integer % cluster_count


def calculate_cluster_bootstrap(
    records: Sequence[dict[str, Any]],
    *,
    analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    interval = analysis_spec["interval_method"]
    resampling_count = int(analysis_spec["resampling_count"])
    bootstrap_seed = int(interval["bootstrap_seed"])
    family_clusters: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for record in records:
        family_id = str(record["family_id"])
        cluster_id = str(record["latent_instance_id"])
        family_clusters.setdefault(family_id, {}).setdefault(cluster_id, []).append(
            record
        )
    if not family_clusters:
        raise ValueError("bootstrap requires family-stratified records")
    minimum_clusters = int(interval["minimum_unique_clusters_per_stratum"])
    if any(len(clusters) < minimum_clusters for clusters in family_clusters.values()):
        raise ValueError("bootstrap family stratum has too few unique latent clusters")
    cluster_counts = {
        family_id: len(clusters)
        for family_id, clusters in sorted(family_clusters.items())
    }
    distributions: dict[str, list[float]] = {
        "preserve_recall": [],
        "reject_recall": [],
        "balanced_accuracy": [],
        "out_of_library_abstention_rate": [],
    }
    for replicate_index in range(resampling_count):
        sampled_records: list[dict[str, Any]] = []
        for family_id, clusters in sorted(family_clusters.items()):
            cluster_ids = sorted(clusters)
            for draw_index in range(len(cluster_ids)):
                selected_index = _bootstrap_draw_index(
                    seed=bootstrap_seed,
                    replicate_index=replicate_index,
                    family_id=family_id,
                    draw_index=draw_index,
                    cluster_count=len(cluster_ids),
                )
                sampled_records.extend(clusters[cluster_ids[selected_index]])
        estimates = calculate_point_estimates(sampled_records)
        for endpoint in distributions:
            distributions[endpoint].append(estimates[endpoint])
    point_estimates = calculate_point_estimates(records)
    lower_probability, upper_probability = [
        float(value) for value in interval["tail_probabilities"]
    ]
    confidence_intervals = {
        endpoint: {
            "point_estimate": point_estimates[endpoint],
            "lower": round(_type7_quantile(values, lower_probability), 12),
            "upper": round(_type7_quantile(values, upper_probability), 12),
        }
        for endpoint, values in distributions.items()
    }
    return {
        "method_id": interval["method_id"],
        "confidence_level": interval["confidence_level"],
        "tail_probabilities": interval["tail_probabilities"],
        "quantile_definition": interval["quantile_definition"],
        "randomness_id": PRIMARY_EVALUATOR_CONFIGURATION["bootstrap_randomness"],
        "bootstrap_seed": bootstrap_seed,
        "resampling_count": resampling_count,
        "resampling_unit": analysis_spec["latent_instance_resampling_unit"]["unit"],
        "stratification_field": interval["stratification_field"],
        "retain_matched_conditions_with_cluster": interval[
            "retain_matched_conditions_with_cluster"
        ],
        "family_cluster_counts": cluster_counts,
        "confidence_intervals": confidence_intervals,
        "bootstrap_distribution_canonical_sha256": _canonical_json_value_sha256(
            distributions
        ),
        "raw_bootstrap_distribution_persisted": False,
        "replication_interval_included": False,
    }


def _matched_control_checks(
    records: Sequence[dict[str, Any]],
    *,
    protocol: dict[str, Any],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for group in protocol["matched_control_policy"]["groups"]:
        for latent_index in LATENT_INDICES:
            selected = {
                str(record["condition_id"]): record
                for record in records
                if record["family_id"] == group["family_id"]
                and record["latent_index"] == latent_index
            }
            preserving = selected.get(str(group["preserving_condition_id"]))
            destructive = selected.get(str(group["destructive_condition_id"]))
            passed = bool(
                preserving
                and destructive
                and preserving["latent_instance_id"]
                == destructive["latent_instance_id"]
                and preserving["actual_decision"] == "PRESERVE"
                and destructive["actual_decision"] == "REJECT"
            )
            checks.append(
                {
                    "matched_control_group_id": group["matched_control_group_id"],
                    "latent_index": latent_index,
                    "latent_instance_id": (
                        preserving["latent_instance_id"] if preserving else None
                    ),
                    "passed": passed,
                }
            )
    return checks


def _control_outcome(
    records: Sequence[dict[str, Any]],
    *,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    matched_checks = _matched_control_checks(records, protocol=protocol)
    constraints = {
        "all_preserving_controls_classified_PRESERVE": all(
            record["actual_decision"] == "PRESERVE"
            for record in records
            if record["control_role"] == "PRESERVING_CONTROL"
        ),
        "all_destructive_controls_classified_REJECT": all(
            record["actual_decision"] == "REJECT"
            for record in records
            if record["control_role"] == "DESTRUCTIVE_CONTROL"
        ),
        "all_no_geometry_controls_classified_REJECT": all(
            record["actual_decision"] == "REJECT"
            for record in records
            if record["control_role"] == "NO_GEOMETRY_CONTROL"
        ),
        "all_out_of_library_conditions_return_ABSTAIN": all(
            record["actual_decision"] == "ABSTAIN"
            for record in records
            if record["control_role"] == "OUT_OF_LIBRARY"
        ),
        "all_condition_decisions_match_expected": all(
            record["decision_match"] is True for record in records
        ),
        "all_matched_control_pairs_pass": all(
            check["passed"] is True for check in matched_checks
        ),
    }
    return {
        "required_constraints": constraints,
        "matched_control_checks": matched_checks,
        "all_required_constraints_passed": all(constraints.values()),
    }


def _support_summary(
    records: Sequence[dict[str, Any]],
    *,
    split_role: str,
) -> dict[str, Any]:
    case_bindings = [
        {
            "support_case_id": record["support_case_id"],
            "support_case_canonical_sha256": record[
                "support_case_canonical_sha256"
            ],
            "observer_output_canonical_sha256": record[
                "observer_output_canonical_sha256"
            ],
            "metric_calculation_canonical_sha256": record[
                "metric_calculation_canonical_sha256"
            ],
            "condition_id": record["condition_id"],
            "latent_index": record["latent_index"],
            "latent_instance_id": record["latent_instance_id"],
            "pair_count": record["pair_count"],
            "PS_v1": record["PS_v1"],
            "PSE_v1": record["PSE_v1"],
            "actual_decision": record["actual_decision"],
        }
        for record in records
    ]
    binding_payload = {
        "split_role": split_role,
        "case_bindings": case_bindings,
    }
    digest = canonical_json_sha256(binding_payload)
    condition_counts = {
        condition_id: sum(
            record["condition_id"] == condition_id for record in records
        )
        for condition_id in sorted({str(record["condition_id"]) for record in records})
    }
    return {
        "support_id": f"known_geometry_{split_role.lower()}_support_v1_{digest[:20]}",
        "canonical_sha256": digest,
        "canonical_sha256_hash_scope": (
            "canonical_split_role_case_metric_and_decision_bindings"
        ),
        "split_role": split_role,
        "case_count": len(records),
        "pair_count": sum(int(record["pair_count"]) for record in records),
        "condition_counts": condition_counts,
        "latent_index_counts": {
            str(latent_index): sum(
                record["latent_index"] == latent_index for record in records
            )
            for latent_index in LATENT_INDICES
        },
        "latent_instance_ids": sorted(
            {str(record["latent_instance_id"]) for record in records}
        ),
        "case_bindings": case_bindings,
    }


def _upstream_bindings(
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> dict[str, Any]:
    return {
        "protocol_binding": {
            "protocol_id": protocol["protocol_id"],
            "canonical_sha256": canonical_json_sha256(protocol),
        },
        "formal_metric_binding": {
            "protocol_id": formal_metric_protocol["protocol_id"],
            "canonical_sha256": canonical_json_sha256(formal_metric_protocol),
        },
        "generator_validation_binding": {
            "generator_validation_id": generator_validation[
                "generator_validation_id"
            ],
            "canonical_sha256": canonical_json_sha256(generator_validation),
        },
        "analysis_spec_binding": {
            "analysis_spec_id": analysis_spec["analysis_spec_id"],
            "canonical_sha256": canonical_json_sha256(analysis_spec),
        },
        "calibration_lock_binding": {
            "calibration_lock_id": calibration_lock["calibration_lock_id"],
            "canonical_sha256": canonical_json_sha256(calibration_lock),
        },
    }


def _assemble_success_report(
    records: Sequence[dict[str, Any]],
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> dict[str, Any]:
    ordered_records = sorted(
        (dict(record) for record in records),
        key=lambda record: (str(record["condition_id"]), int(record["latent_index"])),
    )
    _assert_record_coverage(
        ordered_records,
        protocol=protocol,
        split_role=PRIMARY_SPLIT_ROLE,
        calibration_lock=calibration_lock,
    )
    support = _support_summary(ordered_records, split_role=PRIMARY_SPLIT_ROLE)
    point_estimates = calculate_point_estimates(ordered_records)
    uncertainty = calculate_cluster_bootstrap(
        ordered_records,
        analysis_spec=analysis_spec,
    )
    control_outcome = _control_outcome(ordered_records, protocol=protocol)
    primary_passed = bool(control_outcome["all_required_constraints_passed"])
    upstream = _upstream_bindings(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
        calibration_lock=calibration_lock,
    )
    calibration_latent_ids = set(
        calibration_lock["scale_support"]["latent_instance_ids"]
    ).union(calibration_lock["threshold_support"]["latent_instance_ids"])
    primary_latent_ids = set(support["latent_instance_ids"])
    overlap = sorted(calibration_latent_ids.intersection(primary_latent_ids))
    if overlap:
        raise ValueError("primary and calibration latent-instance support overlaps")
    identity_payload = {
        "calibration_lock_canonical_sha256": upstream["calibration_lock_binding"][
            "canonical_sha256"
        ],
        "evaluator_configuration_canonical_sha256": canonical_json_sha256(
            PRIMARY_EVALUATOR_CONFIGURATION
        ),
        "primary_support_canonical_sha256": support["canonical_sha256"],
        "bootstrap_distribution_canonical_sha256": uncertainty[
            "bootstrap_distribution_canonical_sha256"
        ],
        "primary_evaluation_passed": primary_passed,
    }
    evaluation_digest = canonical_json_sha256(identity_payload)
    return {
        "schema_version": PRIMARY_EVALUATION_SCHEMA_VERSION,
        "primary_evaluation_id": (
            f"known_geometry_primary_evaluation_v1_{evaluation_digest[:20]}"
        ),
        "evidence_class": PRIMARY_EVALUATION_EVIDENCE_CLASS,
        "claim_classification": PRIMARY_EVALUATION_CLAIM_CLASSIFICATION,
        **upstream,
        "evaluator_configuration": PRIMARY_EVALUATOR_CONFIGURATION,
        "evaluator_configuration_canonical_sha256": canonical_json_sha256(
            PRIMARY_EVALUATOR_CONFIGURATION
        ),
        "metric_lock": calibration_lock["metric_lock"],
        "primary_support": support,
        "primary_metric_records": ordered_records,
        "point_estimates": point_estimates,
        "uncertainty": uncertainty,
        "control_outcome": control_outcome,
        "baseline_status": {
            "observed_pairwise_distance": "executed_as_primary_observer",
            "rank_only_distance": "not_executed_without_separate_frozen_numeric_decision_contract",
            "seeded_distance_permutation": "represented_by_preregistered_no_geometry_control_not_fit_as_separate_endpoint",
        },
        "split_isolation": {
            "calibration_primary_latent_instance_overlap_count": len(overlap),
            "calibration_primary_latent_instance_overlap": overlap,
            "replication_support_read": False,
        },
        "stage_scope": {
            "stage_id": "stage2e_known_geometry_primary_evaluation",
            "split_role": PRIMARY_SPLIT_ROLE,
            "one_shot_execution_authorized": True,
            "primary_evaluation_attempted": True,
            "primary_evaluation_completed": True,
            "primary_evaluation_execution_count": 1,
            "primary_payload_pass_count": 1,
            "validation_recomputed_primary_payloads": False,
            "scale_or_threshold_refit": False,
            "primary_feedback_used_for_selection": False,
            "replication_executed": False,
        },
        "primary_evaluation_passed": primary_passed,
        "outcome_status": "PASS" if primary_passed else "FAIL_CONTROLS",
        "replication_prerequisite_satisfied": primary_passed,
        "raw_payloads_persisted": False,
        "raw_payload_content_rendered": False,
        "model_inference_used": False,
        "replication_executed": False,
        "scientific_claim_ready": False,
        "limitations": [
            "one-shot held-out synthetic known-geometry primary evaluation only; not replication or model evidence",
            "PS_v1 measures frame-relative pairwise distance preservation and does not establish topology or mechanism",
            "rank-only distance lacks a separately frozen numeric decision contract and is not executed as a second endpoint",
            "validation recomputes decisions and statistics from persisted summaries without reopening primary payloads",
            "replication remains unexecuted and scientific claims remain blocked",
        ],
    }


def _assemble_failure_report(
    *,
    failure_code: str,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> dict[str, Any]:
    upstream = _upstream_bindings(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
        calibration_lock=calibration_lock,
    )
    identity_payload = {
        "calibration_lock_canonical_sha256": upstream["calibration_lock_binding"][
            "canonical_sha256"
        ],
        "evaluator_configuration_canonical_sha256": canonical_json_sha256(
            PRIMARY_EVALUATOR_CONFIGURATION
        ),
        "failure_code": failure_code,
    }
    digest = canonical_json_sha256(identity_payload)
    return {
        "schema_version": PRIMARY_EVALUATION_SCHEMA_VERSION,
        "primary_evaluation_id": (
            f"known_geometry_primary_evaluation_failure_v1_{digest[:20]}"
        ),
        "evidence_class": PRIMARY_EVALUATION_EVIDENCE_CLASS,
        "claim_classification": PRIMARY_EVALUATION_CLAIM_CLASSIFICATION,
        **upstream,
        "evaluator_configuration": PRIMARY_EVALUATOR_CONFIGURATION,
        "evaluator_configuration_canonical_sha256": canonical_json_sha256(
            PRIMARY_EVALUATOR_CONFIGURATION
        ),
        "metric_lock": calibration_lock["metric_lock"],
        "execution_errors": [{"failure_code": failure_code}],
        "stage_scope": {
            "stage_id": "stage2e_known_geometry_primary_evaluation",
            "split_role": PRIMARY_SPLIT_ROLE,
            "one_shot_execution_authorized": True,
            "primary_evaluation_attempted": True,
            "primary_evaluation_completed": False,
            "primary_evaluation_execution_count": 1,
            "primary_payload_pass_count": 1,
            "validation_recomputed_primary_payloads": False,
            "scale_or_threshold_refit": False,
            "primary_feedback_used_for_selection": False,
            "replication_executed": False,
        },
        "primary_evaluation_passed": False,
        "outcome_status": "FAIL_EXECUTION",
        "replication_prerequisite_satisfied": False,
        "raw_payloads_persisted": False,
        "raw_payload_content_rendered": False,
        "model_inference_used": False,
        "replication_executed": False,
        "scientific_claim_ready": False,
        "limitations": [
            "primary evaluation execution failed and the failure is preserved without raw payloads",
            "no complete-case deletion, imputation, threshold tuning, or retry is authorized",
            "replication and scientific claims remain blocked",
        ],
    }


def execute_primary_evaluation(
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
    authorize_one_shot_primary_evaluation: bool,
) -> dict[str, Any]:
    _validate_upstream(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
        calibration_lock=calibration_lock,
    )
    if authorize_one_shot_primary_evaluation is not True:
        raise ValueError("explicit one-shot PRIMARY_EVALUATION authorization is required")
    try:
        records = score_known_geometry_support(
            protocol=protocol,
            analysis_spec=analysis_spec,
            calibration_lock=calibration_lock,
            split_role=PRIMARY_SPLIT_ROLE,
            primary_execution_authorized=True,
        )
        return _assemble_success_report(
            records,
            protocol=protocol,
            formal_metric_protocol=formal_metric_protocol,
            generator_validation=generator_validation,
            analysis_spec=analysis_spec,
            calibration_lock=calibration_lock,
        )
    except (ArithmeticError, KeyError, TypeError, ValueError) as error:
        return _assemble_failure_report(
            failure_code=f"primary_evaluation_execution_error:{type(error).__name__}",
            protocol=protocol,
            formal_metric_protocol=formal_metric_protocol,
            generator_validation=generator_validation,
            analysis_spec=analysis_spec,
            calibration_lock=calibration_lock,
        )


def build_primary_evaluator_validation(
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> dict[str, Any]:
    _validate_upstream(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
        calibration_lock=calibration_lock,
    )
    records = score_known_geometry_support(
        protocol=protocol,
        analysis_spec=analysis_spec,
        calibration_lock=calibration_lock,
        split_role=NONHELDOUT_VALIDATION_ROLE,
    )
    _assert_record_coverage(
        records,
        protocol=protocol,
        split_role=NONHELDOUT_VALIDATION_ROLE,
        calibration_lock=calibration_lock,
    )
    support = _support_summary(records, split_role=NONHELDOUT_VALIDATION_ROLE)
    uncertainty = calculate_cluster_bootstrap(records, analysis_spec=analysis_spec)
    return {
        "schema_version": PRIMARY_EVALUATOR_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRIMARY_EVALUATOR_NONHELDOUT_SOFTWARE_VALIDATION",
        "claim_classification": "evaluator_validation_not_primary_measurement_evidence",
        "valid": True,
        "errors": [],
        "evaluator_configuration_canonical_sha256": canonical_json_sha256(
            PRIMARY_EVALUATOR_CONFIGURATION
        ),
        "calibration_lock_id": calibration_lock["calibration_lock_id"],
        "calibration_lock_canonical_sha256": canonical_json_sha256(calibration_lock),
        "validation_support_role": NONHELDOUT_VALIDATION_ROLE,
        "validation_support_id": support["support_id"],
        "validation_support_canonical_sha256": support["canonical_sha256"],
        "validation_case_count": support["case_count"],
        "validation_pair_count": support["pair_count"],
        "bootstrap_distribution_canonical_sha256": uncertainty[
            "bootstrap_distribution_canonical_sha256"
        ],
        "held_out_payloads_read": False,
        "primary_evaluation_executed": False,
        "replication_executed": False,
        "raw_payloads_persisted": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "limitations": [
            "validates evaluator, decision, support, and bootstrap software on METRIC_TRAINING only",
            "does not read PRIMARY_EVALUATION or REPLICATION payloads",
            "does not authorize claims or replace the explicit one-shot execution flag",
        ],
    }


def validate_primary_evaluation_report(
    report: dict[str, Any],
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        _validate_upstream(
            protocol=protocol,
            formal_metric_protocol=formal_metric_protocol,
            generator_validation=generator_validation,
            analysis_spec=analysis_spec,
            calibration_lock=calibration_lock,
        )
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"upstream_validation_error:{type(error).__name__}")
    if report.get("schema_version") != PRIMARY_EVALUATION_SCHEMA_VERSION:
        errors.append("invalid_primary_evaluation_schema_version")
    if report.get("evidence_class") != PRIMARY_EVALUATION_EVIDENCE_CLASS:
        errors.append("invalid_primary_evaluation_evidence_class")
    if report.get("claim_classification") != PRIMARY_EVALUATION_CLAIM_CLASSIFICATION:
        errors.append("invalid_primary_evaluation_claim_classification")
    false_fields = (
        "raw_payloads_persisted",
        "raw_payload_content_rendered",
        "model_inference_used",
        "replication_executed",
        "scientific_claim_ready",
    )
    if any(report.get(field) is not False for field in false_fields):
        errors.append("primary_evaluation_claim_or_scope_boundary_violation")
    prohibited = sorted(
        PRIMARY_PROHIBITED_PERSISTED_FIELDS.intersection(_iter_field_names(report))
    )
    if prohibited:
        errors.append("primary_evaluation_contains_raw_or_forbidden_fields")
    stage_scope = report.get("stage_scope")
    if (
        not isinstance(stage_scope, dict)
        or stage_scope.get("split_role") != PRIMARY_SPLIT_ROLE
        or stage_scope.get("one_shot_execution_authorized") is not True
        or stage_scope.get("primary_evaluation_attempted") is not True
        or stage_scope.get("primary_evaluation_execution_count") != 1
        or stage_scope.get("primary_payload_pass_count") != 1
        or stage_scope.get("validation_recomputed_primary_payloads") is not False
        or stage_scope.get("scale_or_threshold_refit") is not False
        or stage_scope.get("primary_feedback_used_for_selection") is not False
        or stage_scope.get("replication_executed") is not False
    ):
        errors.append("invalid_primary_evaluation_stage_scope")

    expected: dict[str, Any] | None = None
    completed = isinstance(stage_scope, dict) and stage_scope.get(
        "primary_evaluation_completed"
    ) is True
    try:
        if completed:
            records = report.get("primary_metric_records")
            if not isinstance(records, list):
                raise ValueError("completed primary evaluation requires metric records")
            expected = _assemble_success_report(
                records,
                protocol=protocol,
                formal_metric_protocol=formal_metric_protocol,
                generator_validation=generator_validation,
                analysis_spec=analysis_spec,
                calibration_lock=calibration_lock,
            )
        else:
            raw_errors = report.get("execution_errors")
            if (
                not isinstance(raw_errors, list)
                or len(raw_errors) != 1
                or not isinstance(raw_errors[0], dict)
                or not isinstance(raw_errors[0].get("failure_code"), str)
            ):
                raise ValueError("failed primary evaluation requires one failure code")
            expected = _assemble_failure_report(
                failure_code=raw_errors[0]["failure_code"],
                protocol=protocol,
                formal_metric_protocol=formal_metric_protocol,
                generator_validation=generator_validation,
                analysis_spec=analysis_spec,
                calibration_lock=calibration_lock,
            )
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"report_recomputation_error:{type(error).__name__}:{error}")
    if expected is not None and canonical_json_sha256(report) != canonical_json_sha256(
        expected
    ):
        errors.append("primary_evaluation_report_does_not_match_bound_summary_recomputation")
    return {
        "schema_version": PRIMARY_EVALUATION_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRIMARY_EVALUATION_PACKAGE_SOFTWARE_CHECK",
        "claim_classification": "primary_evaluation_validation_not_replication_or_model_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "primary_evaluation_id": report.get("primary_evaluation_id"),
        "primary_evaluation_canonical_sha256": canonical_json_sha256(report),
        "primary_evaluation_completed": completed,
        "primary_evaluation_passed": report.get("primary_evaluation_passed"),
        "outcome_status": report.get("outcome_status"),
        "validation_recomputed_primary_payloads": False,
        "replication_executed": False,
        "scientific_claim_ready": False,
        "limitations": [
            "validates lineage, persisted metric summaries, decisions, controls, and bootstrap aggregation",
            "does not reopen primary payloads, execute replication, run model inference, or validate scientific claims",
        ],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_package_manifest(report_path: Path, report: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": PRIMARY_EVALUATION_PACKAGE_MANIFEST_SCHEMA_VERSION,
        "evidence_class": PRIMARY_EVALUATION_EVIDENCE_CLASS,
        "claim_classification": PRIMARY_EVALUATION_CLAIM_CLASSIFICATION,
        "primary_evaluation_id": report["primary_evaluation_id"],
        "primary_evaluation_canonical_sha256": canonical_json_sha256(report),
        "calibration_lock_binding": report["calibration_lock_binding"],
        "exact_file_set": sorted(EXPECTED_PACKAGE_FILES),
        "files": [{"path": REPORT_FILENAME, "sha256": _sha256_file(report_path)}],
        "primary_evaluation_passed": report["primary_evaluation_passed"],
        "raw_payloads_persisted": False,
        "replication_executed": False,
        "scientific_claim_ready": False,
    }


def _validate_output_dir(*, output_dir: Path, repo_root: Path) -> Path:
    declared_output = output_dir.expanduser()
    if declared_output.is_symlink():
        raise ValueError("primary evaluation output directory must not be a symlink")
    resolved_output = declared_output.resolve()
    assert_path_outside_repo(resolved_output, repo_root.resolve())
    if resolved_output.exists():
        if not resolved_output.is_dir():
            raise ValueError("primary evaluation output path must be a directory")
        if any(resolved_output.iterdir()):
            raise ValueError("primary evaluation output directory must be absent or empty")
    else:
        resolved_output.mkdir(parents=True)
    return resolved_output


def write_primary_evaluation_package(
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
    authorize_one_shot_primary_evaluation: bool,
) -> dict[str, str]:
    resolved_output = _validate_output_dir(output_dir=output_dir, repo_root=repo_root)
    report = execute_primary_evaluation(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
        calibration_lock=calibration_lock,
        authorize_one_shot_primary_evaluation=authorize_one_shot_primary_evaluation,
    )
    validation = validate_primary_evaluation_report(
        report,
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
        calibration_lock=calibration_lock,
    )
    if not validation["valid"]:
        raise ValueError(
            "primary evaluation report validation failed: "
            + ", ".join(validation["errors"])
        )
    report_path = resolved_output / REPORT_FILENAME
    write_json_object(report_path, report)
    manifest_path = resolved_output / MANIFEST_FILENAME
    write_json_object(manifest_path, build_package_manifest(report_path, report))
    return {
        "report_dir": str(resolved_output),
        "report": str(report_path),
        "manifest": str(manifest_path),
    }


def validate_primary_evaluation_package(
    report_dir: Path,
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
    calibration_lock: dict[str, Any],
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
    report: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            report = load_json_object(resolved_dir / REPORT_FILENAME)
            manifest = load_json_object(resolved_dir / MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"package_json_load_error:{type(error).__name__}")
    report_validation = (
        validate_primary_evaluation_report(
            report,
            protocol=protocol,
            formal_metric_protocol=formal_metric_protocol,
            generator_validation=generator_validation,
            analysis_spec=analysis_spec,
            calibration_lock=calibration_lock,
        )
        if report
        else {"valid": False, "errors": ["missing_primary_evaluation_report"]}
    )
    if not report_validation["valid"]:
        errors.extend(f"report:{error}" for error in report_validation["errors"])
    if manifest:
        if manifest.get("schema_version") != (
            PRIMARY_EVALUATION_PACKAGE_MANIFEST_SCHEMA_VERSION
        ):
            errors.append("invalid_package_manifest_schema_version")
        if manifest.get("exact_file_set") != sorted(EXPECTED_PACKAGE_FILES):
            errors.append("manifest_exact_file_set_mismatch")
        expected_manifest = build_package_manifest(
            resolved_dir / REPORT_FILENAME,
            report,
        )
        if canonical_json_sha256(manifest) != canonical_json_sha256(expected_manifest):
            errors.append("package_manifest_does_not_match_report")
    return {
        "schema_version": PRIMARY_EVALUATION_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRIMARY_EVALUATION_PACKAGE_CHECK",
        "claim_classification": "primary_package_validation_not_replication_or_model_evidence",
        "report_dir": str(resolved_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "primary_evaluation_id": report.get("primary_evaluation_id"),
        "primary_evaluation_canonical_sha256": (
            canonical_json_sha256(report) if report else None
        ),
        "primary_evaluation_passed": report.get("primary_evaluation_passed"),
        "outcome_status": report.get("outcome_status"),
        "validation_recomputed_primary_payloads": False,
        "replication_executed": False,
        "scientific_claim_ready": False,
        "limitations": [
            "validates exact files, hashes, lineage, summary calculations, and raw-payload exclusion",
            "does not reopen primary payloads or execute replication or model inference",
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
    calibration_lock_path: Path | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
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
    calibration_lock = (
        build_known_geometry_calibration_lock(
            protocol=protocol,
            formal_metric_protocol=formal_metric_protocol,
            generator_validation=generator_validation,
            analysis_spec=analysis_spec,
        )
        if calibration_lock_path is None
        else load_json_object(_resolve(repo_root, calibration_lock_path))
    )
    _validate_upstream(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
        calibration_lock=calibration_lock,
    )
    return (
        protocol,
        formal_metric_protocol,
        generator_validation,
        analysis_spec,
        calibration_lock,
    )


def _add_input_arguments(
    parser: argparse.ArgumentParser,
    *,
    calibration_lock_required: bool,
) -> None:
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
    parser.add_argument(
        "--calibration-lock",
        type=Path,
        required=calibration_lock_required,
        help=(
            "Outside-Git Stage 2D lock. The validator regenerates the exact lock "
            "in memory when omitted; execution requires this path explicitly."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Execute the one-shot Stage 2E known-geometry PRIMARY_EVALUATION."
    )
    _add_input_arguments(parser, calibration_lock_required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--authorize-one-shot-primary-evaluation",
        action="store_true",
        help="Required explicit authorization to read PRIMARY_EVALUATION support exactly once.",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        protocol, formal, generator, analysis, lock = _load_inputs(
            repo_root=repo_root,
            protocol_path=args.protocol,
            formal_metric_protocol_path=args.formal_metric_protocol,
            analysis_spec_path=args.analysis_spec,
            generator_validation_path=args.generator_validation,
            calibration_lock_path=args.calibration_lock,
        )
        paths = write_primary_evaluation_package(
            protocol=protocol,
            formal_metric_protocol=formal,
            generator_validation=generator,
            analysis_spec=analysis,
            calibration_lock=lock,
            output_dir=args.output_dir,
            repo_root=repo_root,
            authorize_one_shot_primary_evaluation=(
                args.authorize_one_shot_primary_evaluation
            ),
        )
        validation = validate_primary_evaluation_package(
            Path(paths["report_dir"]),
            protocol=protocol,
            formal_metric_protocol=formal,
            generator_validation=generator,
            analysis_spec=analysis,
            calibration_lock=lock,
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        emit_validation_result(
            {
                "schema_version": "sno.known_geometry_primary_evaluation_write.v1",
                "valid": False,
                "errors": [f"primary_evaluation_write_error:{type(error).__name__}:{error}"],
                "primary_evaluation_executed": False,
                "replication_executed": False,
                "scientific_claim_ready": False,
            }
        )
        return
    emit_validation_result(
        {
            "schema_version": "sno.known_geometry_primary_evaluation_write.v1",
            "valid": validation["valid"],
            "errors": validation["errors"],
            "paths": paths,
            "primary_evaluation_passed": validation["primary_evaluation_passed"],
            "outcome_status": validation["outcome_status"],
            "validation": validation,
            "replication_executed": False,
            "scientific_claim_ready": False,
        }
    )


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate Stage 2E evaluator software without held-out reads, or validate "
            "an existing primary-evaluation package without reopening primary payloads."
        )
    )
    _add_input_arguments(parser, calibration_lock_required=False)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        protocol, formal, generator, analysis, lock = _load_inputs(
            repo_root=repo_root,
            protocol_path=args.protocol,
            formal_metric_protocol_path=args.formal_metric_protocol,
            analysis_spec_path=args.analysis_spec,
            generator_validation_path=args.generator_validation,
            calibration_lock_path=args.calibration_lock,
        )
        if args.report_dir is None:
            validation = build_primary_evaluator_validation(
                protocol=protocol,
                formal_metric_protocol=formal,
                generator_validation=generator,
                analysis_spec=analysis,
                calibration_lock=lock,
            )
        else:
            validation = validate_primary_evaluation_package(
                args.report_dir,
                protocol=protocol,
                formal_metric_protocol=formal,
                generator_validation=generator,
                analysis_spec=analysis,
                calibration_lock=lock,
            )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": PRIMARY_EVALUATION_PACKAGE_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "PRIMARY_EVALUATION_PACKAGE_CHECK",
            "claim_classification": "primary_package_validation_not_replication_or_model_evidence",
            "valid": False,
            "errors": [f"primary_evaluation_input_error:{type(error).__name__}:{error}"],
            "primary_evaluation_executed": False,
            "replication_executed": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
