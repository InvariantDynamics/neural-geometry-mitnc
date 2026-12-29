from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.formal_metrics import (
    FORMAL_METRIC_PROTOCOL_ID,
    validate_formal_metric_protocol,
)
from neural_geometry.known_geometry_generator import (
    GENERATOR_VALIDATION_SCHEMA_VERSION,
    build_generator_validation_report,
    validate_generator_validation_report,
)
from neural_geometry.known_geometry_protocol import (
    FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256,
    KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256,
    KNOWN_GEOMETRY_PROTOCOL_ID,
    validate_known_geometry_protocol,
)


ANALYSIS_SPEC_SCHEMA_VERSION = "sno.known_geometry_analysis_spec.v1"
ANALYSIS_SPEC_VALIDATION_SCHEMA_VERSION = "sno.known_geometry_analysis_spec_validation.v1"
ANALYSIS_SPEC_ID = "known_geometry_analysis_spec_v1"
ANALYSIS_SPEC_EVIDENCE_CLASS = "PRECALIBRATION_ANALYSIS_SPECIFICATION"
ANALYSIS_SPEC_CLAIM_CLASSIFICATION = "analysis_specification_not_measurement_evidence"
ANALYSIS_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json"
)
KNOWN_GEOMETRY_PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)
FORMAL_METRIC_PROTOCOL_PATH = Path("protocols/metric_contracts/sno_formal_metrics_v1.json")
KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256 = (
    "db12a10db156d3916a78889a9d6acc76a2491d99102b1b51e6011c3dbbc42772"
)

PROHIBITED_RESULT_OR_PAYLOAD_FIELDS = {
    "calibration_metric_values",
    "calibration_results",
    "coordinates_2d",
    "latent_truth",
    "metric_value",
    "numeric_threshold",
    "observed_frame",
    "primary_results",
    "replication_results",
    "scale_value",
    "scoring_target",
    "selected_threshold",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_field_names(child)


def _validate_upstream(
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
) -> None:
    if canonical_json_sha256(protocol) != KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256:
        raise ValueError("analysis specification requires the frozen known-geometry protocol digest")
    if canonical_json_sha256(formal_metric_protocol) != FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256:
        raise ValueError("analysis specification requires the frozen formal metric protocol digest")
    protocol_validation = validate_known_geometry_protocol(
        protocol,
        formal_metric_protocol=formal_metric_protocol,
    )
    if not protocol_validation["valid"]:
        raise ValueError(
            "known-geometry protocol validation failed: "
            + ", ".join(protocol_validation["errors"])
        )
    generator_validation_result = validate_generator_validation_report(
        generator_validation,
        protocol=protocol,
    )
    if not generator_validation_result["valid"]:
        raise ValueError(
            "known-geometry generator validation failed: "
            + ", ".join(generator_validation_result["errors"])
        )


def build_known_geometry_analysis_spec(
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
) -> dict[str, Any]:
    _validate_upstream(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
    )
    condition_ids = sorted(
        str(condition["condition_id"])
        for condition in protocol["conditions"]
        if isinstance(condition, dict)
    )
    return {
        "schema_version": ANALYSIS_SPEC_SCHEMA_VERSION,
        "analysis_spec_id": ANALYSIS_SPEC_ID,
        "evidence_class": ANALYSIS_SPEC_EVIDENCE_CLASS,
        "claim_classification": ANALYSIS_SPEC_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "raw_payloads_required": False,
        "model_inference_required": False,
        "protocol_binding": {
            "protocol_id": KNOWN_GEOMETRY_PROTOCOL_ID,
            "canonical_sha256": canonical_json_sha256(protocol),
        },
        "generator_validation_binding": {
            "schema_version": GENERATOR_VALIDATION_SCHEMA_VERSION,
            "generator_validation_id": generator_validation["generator_validation_id"],
            "canonical_sha256": canonical_json_sha256(generator_validation),
            "passed_required": True,
        },
        "formal_metric_binding": {
            "protocol_id": FORMAL_METRIC_PROTOCOL_ID,
            "canonical_sha256": canonical_json_sha256(formal_metric_protocol),
            "primary_metric_id": "PS_v1",
            "companion_audit_metric_id": "PSE_v1",
        },
        "stage_scope": {
            "stage_id": "stage2c_known_geometry_precalibration_analysis_specification",
            "contract_only": True,
            "calibration_payloads_read": False,
            "metric_values_observed": False,
            "numeric_threshold_selected": False,
            "scale_value_selected": False,
            "calibration_lock_authorized": False,
            "primary_evaluation_authorized": False,
            "replication_authorized": False,
        },
        "analysis_population": {
            "condition_ids": condition_ids,
            "threshold_selection_split_role": "CALIBRATION",
            "threshold_selection_expected_decisions": ["PRESERVE", "REJECT"],
            "out_of_library_expected_decision": "ABSTAIN",
            "out_of_library_excluded_from_threshold_fit": True,
            "primary_evaluation_split_role": "PRIMARY_EVALUATION",
            "replication_split_role": "REPLICATION",
            "primary_and_replication_pooling": "forbidden",
            "matched_conditions_remain_clustered": True,
            "calibration_internal_support_policy": "disjoint_latent_instances",
            "calibration_scale_latent_index": 0,
            "calibration_threshold_latent_index": 1,
            "calibration_scale_threshold_latent_overlap": "forbidden",
        },
        "observer_and_metric_policy": {
            "primary_observer_id": "observed_pairwise_distance",
            "observer_adapter_input_fields": ["observed_frame"],
            "immutable_observer_output": "point_id_bound_pairwise_distance_vector",
            "evaluation_pair_order": "lexicographic_unordered_pairs_over_observed_point_ids",
            "observed_distance_metric": "euclidean_l2_or_declared_pairwise_distance_matrix",
            "observed_distance_round_digits": 10,
            "locked_numeric_round_digits": 12,
            "distance_matrix_validation": "finite_nonnegative_symmetric_zero_diagonal",
            "expected_distance_lookup": "scoring_evaluator_only_after_observer_output_is_immutable",
            "expected_distance_axis_index_rule": "p_zero_padded_nonnegative_integer_suffix",
            "expected_distance_matrix_axis_order": "p000_through_p015_ascending",
            "primary_metric_id": "PS_v1",
            "primary_metric_direction": "higher_is_better",
            "companion_audit_metric_id": "PSE_v1",
            "scale_policy": "disjoint_calibration_support",
            "scale_support": "CALIBRATION_preserving_controls_only",
            "scale_estimator": "sum(d_M*d_F)/sum(d_F^2)",
            "scale_scope": "one_global_scale_for_PS_v1_across_pilot_families",
            "baselines": [
                "observed_pairwise_distance",
                "rank_only_distance",
                "seeded_distance_permutation",
            ],
            "deferred_metric_ids": ["SO_v1", "LGD_v1", "LGDisc_v1"],
        },
        "decision_rule": {
            "rule_id": "ps_v1_global_threshold_decision_v1",
            "recognition_precedence": [
                "CONTROL_ROLE_BYPASSES_RECOGNITION_ONLY",
                "NONCONTROL_OUT_OF_LIBRARY_RETURNS_ABSTAIN",
                "OTHERWISE_APPLY_FROZEN_METRIC_DECISION_RULE",
                "COMPARE_OBSERVED_TO_EXPECTED_POSTHOC",
            ],
            "binary_rule": "PRESERVE_if_PS_v1_greater_than_or_equal_to_frozen_threshold_else_REJECT",
            "equality_decision": "PRESERVE",
            "threshold_scope": "one_global_threshold_for_PS_v1_across_all_pilot_families_conditions_and_split_roles",
            "condition_specific_thresholds": "forbidden",
            "allowed_inputs": [
                "metric_id",
                "metric_value",
                "metric_direction",
                "recognition_library_membership",
                "frozen_threshold",
            ],
            "forbidden_inputs": [
                "condition_id",
                "expected_decision",
                "split_role",
                "family_id",
                "seed",
                "ground_truth",
            ],
        },
        "selection_objective": {
            "support_split_role": "CALIBRATION",
            "candidate_threshold_rule": "sorted_unique_finite_PS_v1_values_union_closed_metric_bounds_0_and_1",
            "candidate_metric_value_use": "calibration_only",
            "required_hard_constraints": [
                "all_preserving_controls_classified_PRESERVE",
                "all_destructive_controls_classified_REJECT",
                "all_no_geometry_controls_classified_REJECT",
                "all_out_of_library_conditions_return_ABSTAIN_before_threshold_application",
            ],
            "optimization_target": "maximize_balanced_accuracy_over_PRESERVE_and_REJECT",
            "evaluation_support_feedback": "forbidden",
        },
        "estimator": {
            "primary_endpoint": "balanced_accuracy_preserve_reject",
            "preserve_recall": "mean_indicator_decision_equals_PRESERVE_over_expected_PRESERVE_conditions",
            "reject_recall": "mean_indicator_decision_equals_REJECT_over_expected_REJECT_conditions",
            "balanced_accuracy": "arithmetic_mean_of_preserve_recall_and_reject_recall",
            "abstention_endpoint": "mean_indicator_decision_equals_ABSTAIN_over_out_of_library_conditions",
            "elementary_observation": "condition_decision",
            "independent_statistical_unit": "latent_fixture_instance_seed",
            "matched_control_weighting": "retain_all_conditions_within_resampled_latent_instance",
            "missing_or_nonfinite_policy": "fail_closed_without_imputation_or_complete_case_deletion",
        },
        "tie_break": {
            "ordered_rules": [
                "maximize_minimum_of_preserve_recall_and_reject_recall",
                "maximize_balanced_accuracy",
                "select_highest_numeric_threshold",
            ],
            "numeric_comparison_tolerance": "none_exact_finite_values",
            "unresolved_tie": "fail_closed",
        },
        "failure_rule": {
            "no_candidate_satisfies_hard_constraints": "calibration_lock_not_created",
            "missing_condition_or_split_coverage": "fail_closed",
            "missing_or_nonfinite_metric": "fail_closed",
            "failed_matched_control": "preserve_failure_and_block_claims",
            "cross_split_seed_or_latent_overlap": "fail_closed",
            "target_or_truth_reaches_observer_adapter": "fail_closed",
            "unmappable_duplicate_or_out_of_range_point_id": "fail_closed",
            "primary_or_replication_feedback_used_for_selection": "invalidate_analysis_and_preserve_outputs",
            "out_of_library_reclassified": "forbidden",
        },
        "interval_method": {
            "method_id": "stratified_percentile_cluster_bootstrap_v1",
            "confidence_level": 0.95,
            "tail_probabilities": [0.025, 0.975],
            "quantile_definition": "Hyndman_Fan_type_7_linear_interpolation",
            "stratification_field": "family_id",
            "resample_with_replacement": True,
            "retain_matched_conditions_with_cluster": True,
            "minimum_unique_clusters_per_stratum": 2,
            "bootstrap_seed": 52031,
            "primary_and_replication_intervals_reported_separately": True,
        },
        "resampling_count": 10000,
        "latent_instance_resampling_unit": {
            "unit": "latent_fixture_instance_seed",
            "cluster_id_field": "latent_instance_id",
            "point_pair_or_condition_row_resampling": "forbidden",
            "family_stratification": "required",
        },
        "calibration_lock_requirements": {
            "next_artifact_schema": "sno.known_geometry_calibration_lock.v1",
            "must_bind": [
                "protocol_id",
                "protocol_canonical_sha256",
                "generator_validation_id",
                "generator_validation_canonical_sha256",
                "analysis_spec_id",
                "analysis_spec_canonical_sha256",
            ],
            "must_freeze": [
                "selected_PS_v1_threshold",
                "selected_PS_v1_scale",
                "calibration_support_id_and_canonical_sha256",
                "candidate_objective_table_canonical_sha256",
            ],
            "calibration_payload_read_before_valid_analysis_spec": "forbidden",
        },
        "artifact_policy": {
            "committed_spec_contains_results": False,
            "generated_payload_location": "outside_git",
            "result_package_destination": "absent_or_empty",
            "source_bindings": "canonical_sha256_required",
            "failure_preservation": "required",
        },
        "limitations": [
            "contract-only Stage 2C artifact; no calibration payload or metric value was read",
            "PS_v1 is the smallest formal distance-preservation endpoint and does not validate topology or mechanism",
            "SO_v1, LGD_v1, and LGDisc_v1 remain deferred pending their own justified support contracts",
            "no numeric threshold, scale value, calibration lock, primary result, replication result, or model claim is produced",
        ],
    }


def validate_known_geometry_analysis_spec(
    payload: dict[str, Any],
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_known_geometry_analysis_spec(
            protocol=protocol,
            formal_metric_protocol=formal_metric_protocol,
            generator_validation=generator_validation,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_binding_error:{type(error).__name__}")

    if payload.get("schema_version") != ANALYSIS_SPEC_SCHEMA_VERSION:
        errors.append("invalid_analysis_spec_schema_version")
    if payload.get("analysis_spec_id") != ANALYSIS_SPEC_ID:
        errors.append("invalid_analysis_spec_id")
    if payload.get("evidence_class") != ANALYSIS_SPEC_EVIDENCE_CLASS:
        errors.append("invalid_analysis_spec_evidence_class")
    if payload.get("claim_classification") != ANALYSIS_SPEC_CLAIM_CLASSIFICATION:
        errors.append("invalid_analysis_spec_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if payload.get("raw_payloads_required") is not False:
        errors.append("raw_payloads_must_not_be_required")
    if payload.get("model_inference_required") is not False:
        errors.append("model_inference_must_not_be_required")

    required_analysis_fields = {
        "decision_rule",
        "selection_objective",
        "estimator",
        "tie_break",
        "failure_rule",
        "interval_method",
        "resampling_count",
        "latent_instance_resampling_unit",
    }
    if not required_analysis_fields.issubset(payload):
        errors.append("required_precalibration_analysis_fields_missing")
    stage_scope = payload.get("stage_scope")
    if not isinstance(stage_scope, dict) or any(
        stage_scope.get(field) is not False
        for field in (
            "calibration_payloads_read",
            "metric_values_observed",
            "numeric_threshold_selected",
            "scale_value_selected",
            "calibration_lock_authorized",
            "primary_evaluation_authorized",
            "replication_authorized",
        )
    ):
        errors.append("stage2c_must_remain_precalibration_and_contract_only")
    if not isinstance(stage_scope, dict) or stage_scope.get("contract_only") is not True:
        errors.append("stage2c_contract_only_flag_required")

    if payload.get("resampling_count") != 10000:
        errors.append("resampling_count_must_be_frozen_to_10000")
    interval = payload.get("interval_method")
    if (
        not isinstance(interval, dict)
        or interval.get("method_id") != "stratified_percentile_cluster_bootstrap_v1"
        or interval.get("confidence_level") != 0.95
        or interval.get("stratification_field") != "family_id"
        or interval.get("retain_matched_conditions_with_cluster") is not True
    ):
        errors.append("interval_method_must_be_exact_and_cluster_preserving")
    resampling_unit = payload.get("latent_instance_resampling_unit")
    if (
        not isinstance(resampling_unit, dict)
        or resampling_unit.get("unit") != "latent_fixture_instance_seed"
        or resampling_unit.get("cluster_id_field") != "latent_instance_id"
        or resampling_unit.get("point_pair_or_condition_row_resampling") != "forbidden"
    ):
        errors.append("resampling_unit_must_be_latent_fixture_instance_seed")

    prohibited = sorted(
        PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.intersection(_iter_field_names(payload))
    )
    if prohibited:
        errors.append("analysis_spec_contains_result_or_payload_fields")
    actual_sha256 = canonical_json_sha256(payload)
    builder_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and actual_sha256 != builder_sha256:
        errors.append("analysis_spec_does_not_match_frozen_v1_contract")
    if builder_sha256 != KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256:
        errors.append("frozen_v1_builder_sha256_mismatch")
    if actual_sha256 != KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256:
        errors.append("analysis_spec_canonical_sha256_mismatch")

    return {
        "schema_version": ANALYSIS_SPEC_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRECALIBRATION_ANALYSIS_SPECIFICATION_VALIDATION",
        "claim_classification": "analysis_specification_validation_not_measurement_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "analysis_spec_id": payload.get("analysis_spec_id"),
        "expected_analysis_spec_sha256": KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256,
        "builder_analysis_spec_sha256": builder_sha256,
        "actual_analysis_spec_sha256": actual_sha256,
        "protocol_id": payload.get("protocol_binding", {}).get("protocol_id")
        if isinstance(payload.get("protocol_binding"), dict)
        else None,
        "generator_validation_id": payload.get("generator_validation_binding", {}).get(
            "generator_validation_id"
        )
        if isinstance(payload.get("generator_validation_binding"), dict)
        else None,
        "calibration_payloads_read": False,
        "scientific_claim_ready": False,
        "limitations": [
            "validates the frozen pre-calibration decision and uncertainty contract only",
            "does not read calibration values or authorize a calibration lock, held-out evaluation, replication, or model claim",
        ],
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the frozen Stage 2C known-geometry pre-calibration analysis specification."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)
    parser.add_argument("--protocol", type=Path, default=KNOWN_GEOMETRY_PROTOCOL_PATH)
    parser.add_argument(
        "--formal-metric-protocol",
        type=Path,
        default=FORMAL_METRIC_PROTOCOL_PATH,
    )
    parser.add_argument(
        "--generator-validation",
        type=Path,
        help="Optional outside-Git Stage 2B report; deterministic in-memory regeneration is used when omitted.",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        protocol = load_json_object(_resolve(repo_root, args.protocol))
        formal_metric_protocol = load_json_object(
            _resolve(repo_root, args.formal_metric_protocol)
        )
        formal_validation = validate_formal_metric_protocol(formal_metric_protocol)
        if not formal_validation["valid"]:
            raise ValueError("formal metric protocol validation failed")
        if args.generator_validation is None:
            generator_validation = build_generator_validation_report(protocol)
        else:
            generator_validation = load_json_object(
                _resolve(repo_root, args.generator_validation)
            )
        payload = load_json_object(_resolve(repo_root, args.analysis_spec))
        validation = validate_known_geometry_analysis_spec(
            payload,
            protocol=protocol,
            formal_metric_protocol=formal_metric_protocol,
            generator_validation=generator_validation,
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": ANALYSIS_SPEC_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "PRECALIBRATION_ANALYSIS_SPECIFICATION_VALIDATION",
            "claim_classification": "analysis_specification_validation_not_measurement_evidence",
            "valid": False,
            "errors": [f"analysis_spec_input_error:{type(error).__name__}:{error}"],
            "calibration_payloads_read": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
