from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.formal_metrics import validate_formal_metric_protocol
from neural_geometry.known_geometry_analysis_spec import (
    ANALYSIS_SPEC_PATH,
    FORMAL_METRIC_PROTOCOL_PATH,
    KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256,
)
from neural_geometry.known_geometry_protocol import (
    FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256,
    KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256,
)
from neural_geometry.known_geometry_v2_development_plan import (
    REPORT_FILENAME as DEVELOPMENT_PLAN_FILENAME,
    validate_known_geometry_v2_development_plan_package,
)
from neural_geometry.known_geometry_v2_development_runner import (
    MANIFEST_FILENAME as DEVELOPMENT_MANIFEST_FILENAME,
    SUMMARY_FILENAME as DEVELOPMENT_SUMMARY_FILENAME,
    validate_development_sensitivity_package,
)
from neural_geometry.known_geometry_v2_redesign import (
    V1_PROTOCOL_PATH,
    V2_REDESIGN_SPEC_CANONICAL_SHA256,
    V2_REDESIGN_SPEC_PATH,
    validate_known_geometry_v2_redesign_spec,
)


V2_PREREGISTRATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_calibration_heldout_preregistration.v1"
)
V2_PREREGISTRATION_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_calibration_heldout_preregistration_validation.v1"
)
V2_PREREGISTRATION_SPEC_ID = (
    "known_geometry_v2_calibration_heldout_preregistration_v1"
)
V2_PREREGISTRATION_EVIDENCE_CLASS = (
    "PRECALIBRATION_HELDOUT_PREREGISTRATION_CONTRACT"
)
V2_PREREGISTRATION_CLAIM_CLASSIFICATION = (
    "v2_preregistration_not_calibration_heldout_replication_or_model_evidence"
)
V2_PREREGISTRATION_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json"
)
V2_PREREGISTRATION_SPEC_CANONICAL_SHA256 = (
    "e69f4ca16f1541d32b1a24920942441ce969796a3eb7f9864ebb78baf8fc5663"
)

DEVELOPMENT_PLAN_ID = (
    "known_geometry_v2_development_sensitivity_execution_plan_v1_"
    "c2a55f49cb08d43e6502"
)
DEVELOPMENT_PLAN_CANONICAL_SHA256 = (
    "0e623d418926f359368fb731bfd5671dcb20c939f9d4808f1776e339ff300a16"
)
DEVELOPMENT_EXECUTION_ID = (
    "known_geometry_v2_development_execution_v1_f59c1512325df7ad92c4"
)
DEVELOPMENT_SUMMARY_CANONICAL_SHA256 = (
    "262fffd0351a2cacbf97d4cbb1dcbd00e4e53a991dc9246b384522b2617e169e"
)
DEVELOPMENT_SUMMARY_FILE_SHA256 = (
    "b7de5e248ecc9d8bec8235183da9cbf0b1e29acd6c06d4fb3d83d2c0ddaab906"
)
DEVELOPMENT_MANIFEST_FILE_SHA256 = (
    "a6c5039c33c48c48470a49d9181907860ff8e394942e4cf8092f93c6b145fdb0"
)
DEVELOPMENT_FIT_SUPPORT_DIGEST = (
    "06048f62ecc46a11df79eb4b6273d8e2e2588083cb0bb67a95b3444de88999fa"
)
DEVELOPMENT_CHECK_SUPPORT_DIGEST = (
    "aab9a4d1decbb247aec09c7d55b7b008d9d48dbfd549824066e41f3d2d47aee0"
)

SEED_NAMESPACES = (
    "latent_generation",
    "observation_noise",
    "missingness",
    "control_transform",
)
CONDITION_IDS = (
    "cycle_axis_collapse",
    "cycle_identity",
    "line_identity",
    "line_point_collapse",
    "no_geometry_control",
    "stratified_out_of_recognition_library",
)
PROHIBITED_RESULT_OR_PAYLOAD_FIELDS = {
    "PS_v1",
    "PSE_v1",
    "actual_decision",
    "calibration_case_records",
    "calibration_metric_records",
    "coordinates",
    "development_case_records",
    "development_metric_records",
    "global_scale_candidate",
    "global_threshold_candidate",
    "metric_value",
    "nuisance_cell_summaries",
    "observed_frame",
    "per_case_results",
    "primary_results",
    "raw_payloads",
    "replication_results",
    "selected_PS_v1_scale",
    "selected_PS_v1_threshold",
}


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


def _range_values(
    contract: dict[str, Any],
    *,
    minimum_first: int,
    field: str,
) -> list[int]:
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
        or first < minimum_first
        or last < first
        or count != last - first + 1
    ):
        raise ValueError(f"invalid {field} range")
    return list(range(first, last + 1))


def _seed_values(contract: dict[str, Any]) -> list[int]:
    return _range_values(contract, minimum_first=1, field="reserved seed")


def _cluster_values(contract: dict[str, Any]) -> list[int]:
    return _range_values(contract, minimum_first=0, field="cluster index")


def _support_contract(
    *,
    role: str,
    cluster_count: int,
    seed_namespaces: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if cluster_count not in {16, 32}:
        raise ValueError("unexpected reserved cluster count")
    return {
        "role": role,
        "cluster_index_range": {
            "first": 0,
            "last": cluster_count - 1,
            "count": cluster_count,
        },
        "cluster_count_per_family": cluster_count,
        "family_count": 4,
        "condition_ids": list(CONDITION_IDS),
        "matched_conditions_remain_with_latent_cluster": True,
        "seed_namespaces": {
            namespace: dict(seed_namespaces[namespace])
            for namespace in SEED_NAMESPACES
        },
    }


def _workload(*, cluster_count: int) -> dict[str, Any]:
    case_count_per_cell = len(CONDITION_IDS) * cluster_count
    pair_counts = {0: 120, 2: 91, 4: 66}
    pair_observation_count = 4 * case_count_per_cell * sum(pair_counts.values())
    return {
        "nuisance_cell_count": 12,
        "case_count_per_cell": case_count_per_cell,
        "case_count": 12 * case_count_per_cell,
        "pair_observation_count": pair_observation_count,
        "observation_noise_amplitudes": [0.0, 0.0075, 0.015, 0.03],
        "missing_point_counts": [0, 2, 4],
        "pair_observation_count_per_case_by_missing_point_count": {
            "0": 120,
            "2": 91,
            "4": 66,
        },
    }


def _validate_upstream(
    *,
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
) -> None:
    if canonical_json_sha256(v1_protocol) != KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256:
        raise ValueError("v2 preregistration requires the frozen v1 protocol")
    if (
        canonical_json_sha256(v1_analysis_spec)
        != KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("v2 preregistration requires the frozen v1 analysis spec")
    if canonical_json_sha256(redesign_spec) != V2_REDESIGN_SPEC_CANONICAL_SHA256:
        raise ValueError("v2 preregistration requires the frozen redesign spec")
    if (
        canonical_json_sha256(formal_metric_protocol)
        != FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256
    ):
        raise ValueError("v2 preregistration requires the frozen formal metric protocol")
    if not validate_known_geometry_v2_redesign_spec(
        redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
    )["valid"]:
        raise ValueError("v2 redesign validation failed")
    if not validate_formal_metric_protocol(formal_metric_protocol)["valid"]:
        raise ValueError("formal metric protocol validation failed")


def _validate_development_evidence(
    *,
    development_plan: dict[str, Any] | None,
    development_summary: dict[str, Any] | None,
    external_file_hashes: dict[str, str] | None,
) -> None:
    supplied = (
        development_plan is not None,
        development_summary is not None,
        external_file_hashes is not None,
    )
    if any(supplied) and not all(supplied):
        raise ValueError("development evidence inputs must be supplied together")
    if not any(supplied):
        return
    assert development_plan is not None
    assert development_summary is not None
    assert external_file_hashes is not None
    if development_plan.get("development_plan_id") != DEVELOPMENT_PLAN_ID:
        raise ValueError("development plan id mismatch")
    if canonical_json_sha256(development_plan) != DEVELOPMENT_PLAN_CANONICAL_SHA256:
        raise ValueError("development plan digest mismatch")
    if development_summary.get("development_execution_id") != DEVELOPMENT_EXECUTION_ID:
        raise ValueError("development execution id mismatch")
    if (
        canonical_json_sha256(development_summary)
        != DEVELOPMENT_SUMMARY_CANONICAL_SHA256
    ):
        raise ValueError("development summary canonical digest mismatch")
    if development_summary.get("outcome_status") != "PASS_DEVELOPMENT_GATE":
        raise ValueError("development gate did not pass")
    if development_summary.get("exact_control_decisions_passed") is not True:
        raise ValueError("development exact-control gate did not pass")
    margin = development_summary.get("minimum_two_sided_class_margin")
    if isinstance(margin, bool) or not isinstance(margin, int | float) or margin <= 0:
        raise ValueError("development margin gate did not pass")
    if development_summary.get("fit_support_digest") != DEVELOPMENT_FIT_SUPPORT_DIGEST:
        raise ValueError("development fit support digest mismatch")
    if development_summary.get("check_support_digest") != DEVELOPMENT_CHECK_SUPPORT_DIGEST:
        raise ValueError("development check support digest mismatch")
    if external_file_hashes != {
        DEVELOPMENT_SUMMARY_FILENAME: DEVELOPMENT_SUMMARY_FILE_SHA256,
        DEVELOPMENT_MANIFEST_FILENAME: DEVELOPMENT_MANIFEST_FILE_SHA256,
    }:
        raise ValueError("development package file digest mismatch")


def build_known_geometry_v2_preregistration_spec(
    *,
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    development_plan: dict[str, Any] | None = None,
    development_summary: dict[str, Any] | None = None,
    external_file_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    _validate_upstream(
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
    )
    _validate_development_evidence(
        development_plan=development_plan,
        development_summary=development_summary,
        external_file_hashes=external_file_hashes,
    )
    reserved = redesign_spec["reserved_v2_split_namespaces"]
    calibration = _support_contract(
        role="CALIBRATION",
        cluster_count=32,
        seed_namespaces=reserved["CALIBRATION"],
    )
    primary = _support_contract(
        role="PRIMARY_EVALUATION",
        cluster_count=16,
        seed_namespaces=reserved["PRIMARY_EVALUATION"],
    )
    replication = _support_contract(
        role="REPLICATION",
        cluster_count=16,
        seed_namespaces=reserved["REPLICATION"],
    )
    calibration["internal_fit_partition"] = {
        "scale_fit_cluster_index_range": {"first": 0, "last": 15, "count": 16},
        "threshold_fit_cluster_index_range": {
            "first": 16,
            "last": 31,
            "count": 16,
        },
        "scale_threshold_case_overlap": "forbidden",
        "scale_threshold_seed_overlap": "forbidden",
    }
    calibration["workload"] = _workload(cluster_count=32)
    primary["workload"] = _workload(cluster_count=16)
    replication["workload"] = _workload(cluster_count=16)

    return {
        "schema_version": V2_PREREGISTRATION_SCHEMA_VERSION,
        "preregistration_spec_id": V2_PREREGISTRATION_SPEC_ID,
        "evidence_class": V2_PREREGISTRATION_EVIDENCE_CLASS,
        "claim_classification": V2_PREREGISTRATION_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "model_inference_required": False,
        "raw_payloads_required": False,
        "upstream_bindings": {
            "v1_protocol": {
                "protocol_id": v1_protocol["protocol_id"],
                "canonical_sha256": KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256,
            },
            "v1_analysis_spec": {
                "analysis_spec_id": v1_analysis_spec["analysis_spec_id"],
                "canonical_sha256": KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256,
            },
            "v2_redesign_spec": {
                "redesign_spec_id": redesign_spec["redesign_spec_id"],
                "canonical_sha256": V2_REDESIGN_SPEC_CANONICAL_SHA256,
            },
            "formal_metric_protocol": {
                "protocol_id": formal_metric_protocol["protocol_id"],
                "canonical_sha256": FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256,
            },
        },
        "development_evidence_binding": {
            "development_plan_id": DEVELOPMENT_PLAN_ID,
            "development_plan_canonical_sha256": DEVELOPMENT_PLAN_CANONICAL_SHA256,
            "development_execution_id": DEVELOPMENT_EXECUTION_ID,
            "development_summary_canonical_sha256": DEVELOPMENT_SUMMARY_CANONICAL_SHA256,
            "development_summary_file_sha256": DEVELOPMENT_SUMMARY_FILE_SHA256,
            "development_manifest_file_sha256": DEVELOPMENT_MANIFEST_FILE_SHA256,
            "fit_support_digest": DEVELOPMENT_FIT_SUPPORT_DIGEST,
            "check_support_digest": DEVELOPMENT_CHECK_SUPPORT_DIGEST,
            "required_outcome_status": "PASS_DEVELOPMENT_GATE",
            "required_exact_control_decisions": True,
            "required_minimum_two_sided_class_margin_relation": "strictly_greater_than_zero",
            "development_numeric_scale_or_threshold_copied_into_contract": False,
            "development_support_reuse_for_calibration": "forbidden",
        },
        "admitted_design": {
            "primary_metric_id": "PS_v1",
            "companion_audit_metric_id": "PSE_v1",
            "observer_id": "observed_pairwise_distance",
            "scale_scope": "one_global_scale_across_pilot_families",
            "scale_estimator": "sum(d_M*d_F)/sum(d_F^2)",
            "threshold_rule": (
                "midpoint_of_maximum_reject_PS_v1_and_minimum_preserve_PS_v1_"
                "when_strictly_separated"
            ),
            "threshold_scope": "one_global_threshold_across_all_families_conditions_and_cells",
            "binary_rule": "PRESERVE_if_PS_v1_greater_than_or_equal_to_frozen_threshold_else_REJECT",
            "equality_decision": "PRESERVE",
            "out_of_library_rule": "ABSTAIN_before_threshold_application",
            "numeric_round_digits": 12,
            "condition_or_family_specific_thresholds": "forbidden",
            "diagnostic_ablation_promotion": "forbidden",
            "rank_only_endpoint_status": "deferred_without_frozen_numeric_contract",
        },
        "calibration_contract": {
            "support": calibration,
            "scale_fit": {
                "cluster_index_range": {"first": 0, "last": 15, "count": 16},
                "eligible_condition_ids": ["cycle_identity", "line_identity"],
                "pooling": "all_nuisance_cells_and_pilot_families",
                "expected_decision": "PRESERVE",
                "generated_partition_case_count": 1152,
                "eligible_case_count": 384,
            },
            "threshold_fit": {
                "cluster_index_range": {"first": 16, "last": 31, "count": 16},
                "eligible_expected_decisions": ["PRESERVE", "REJECT"],
                "out_of_library_excluded": True,
                "pooling": "all_nuisance_cells_and_pilot_families",
                "strict_global_class_separation_required": True,
                "generated_partition_case_count": 1152,
                "eligible_case_count": 960,
            },
            "calibration_gate": {
                "complete_declared_support": True,
                "strict_global_class_separation": True,
                "exact_expected_decisions_in_every_nuisance_cell": True,
                "minimum_two_sided_class_margin_in_every_cell": (
                    "strictly_greater_than_zero"
                ),
                "out_of_library_abstention_rate": 1.0,
                "missing_or_nonfinite_policy": "fail_closed",
            },
            "lock_requirements": {
                "exact_file_set": [
                    "calibration_lock.json",
                    "report_package_manifest.json",
                ],
                "location": "outside_git",
                "raw_payload_persistence": "forbidden",
                "per_case_metric_persistence": "forbidden",
                "must_freeze": [
                    "selected_PS_v1_scale",
                    "selected_PS_v1_threshold",
                    "calibration_scale_support_digest",
                    "calibration_threshold_support_digest",
                    "minimum_two_sided_class_margin",
                ],
                "failure_preservation": "required",
            },
            "execution_authorization": {
                "current_contract_authorizes_execution": False,
                "future_runner_requires_exact_flag": "--authorize-v2-calibration-execution",
                "primary_or_replication_access": "forbidden",
                "retry_after_failure": "forbidden_without_new_preregistered_contract",
            },
        },
        "primary_evaluation_contract": {
            "support": primary,
            "required_input": "valid_frozen_v2_calibration_lock",
            "scale_or_threshold_refit": "forbidden",
            "one_shot": True,
            "required_authorization_flag": "--authorize-v2-primary-evaluation",
            "pass_gate": {
                "complete_declared_support": True,
                "exact_expected_decisions_in_every_nuisance_cell": True,
                "minimum_two_sided_class_margin_in_every_cell": "strictly_greater_than_zero",
                "out_of_library_abstention_rate": 1.0,
                "missing_or_nonfinite_policy": "fail_closed",
            },
            "uncertainty": {
                "method": "stratified_percentile_cluster_bootstrap",
                "resampling_unit": "latent_fixture_instance_seed",
                "retain_matched_conditions_with_cluster": True,
                "stratification_field": "family_id",
                "resample_count": 10000,
                "confidence_level": 0.95,
                "bootstrap_seed": 92031,
                "quantile_definition": "Hyndman_Fan_type_7_linear_interpolation",
                "tail_probabilities": [0.025, 0.975],
            },
            "result_package": {
                "exact_file_set": [
                    "primary_evaluation_summary.json",
                    "report_package_manifest.json",
                ],
                "location": "outside_git",
                "raw_payload_persistence": "forbidden",
                "per_case_metric_persistence": "forbidden",
                "failure_preservation": "required",
            },
            "replication_access": "forbidden_unless_primary_passes",
        },
        "replication_contract": {
            "support": replication,
            "required_inputs": [
                "same_valid_frozen_v2_calibration_lock",
                "valid_passing_v2_primary_package",
            ],
            "scale_or_threshold_refit": "forbidden",
            "primary_and_replication_pooling": "forbidden",
            "one_shot": True,
            "required_authorization_flag": "--authorize-v2-replication",
            "failure_preservation": "required",
            "pass_gate": {
                "complete_declared_support": True,
                "exact_expected_decisions_in_every_nuisance_cell": True,
                "minimum_two_sided_class_margin_in_every_cell": (
                    "strictly_greater_than_zero"
                ),
                "out_of_library_abstention_rate": 1.0,
                "missing_or_nonfinite_policy": "fail_closed",
            },
            "uncertainty": {
                "method": "stratified_percentile_cluster_bootstrap",
                "resampling_unit": "latent_fixture_instance_seed",
                "retain_matched_conditions_with_cluster": True,
                "stratification_field": "family_id",
                "resample_count": 10000,
                "confidence_level": 0.95,
                "bootstrap_seed": 92033,
                "quantile_definition": "Hyndman_Fan_type_7_linear_interpolation",
                "tail_probabilities": [0.025, 0.975],
            },
            "result_package": {
                "exact_file_set": [
                    "replication_summary.json",
                    "report_package_manifest.json",
                ],
                "location": "outside_git",
                "raw_payload_persistence": "forbidden",
                "per_case_metric_persistence": "forbidden",
                "failure_preservation": "required",
            },
        },
        "leakage_firewall": {
            "v1_primary_role": "consumed_postmortem_evidence_only",
            "v1_primary_reexecution": "forbidden",
            "v1_primary_metric_feedback": "forbidden",
            "development_support_reuse": "forbidden",
            "calibration_feedback_into_preregistered_rule": "forbidden",
            "primary_feedback_into_calibration_or_rule": "forbidden",
            "replication_feedback_into_any_upstream_artifact": "forbidden",
            "cross_split_seed_or_case_overlap": "fail_closed",
            "target_or_truth_reaches_observer_adapter": "fail_closed",
        },
        "stage_scope": {
            "stage_id": "stage2f3_known_geometry_v2_preregistration",
            "contract_only": True,
            "development_package_values_read_during_default_validation": False,
            "reserved_v2_payloads_read": False,
            "calibration_payloads_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "numeric_scale_selected": False,
            "numeric_threshold_selected": False,
            "v2_calibration_authorized": False,
            "v2_primary_evaluation_authorized": False,
            "v2_replication_authorized": False,
        },
        "artifact_policy": {
            "committed_spec_contains_development_metric_values": False,
            "generated_payload_location": "outside_git",
            "digest_and_aggregate_packages_only": True,
            "failure_preservation": "required",
        },
        "stop_conditions": [
            "development_package_digest_or_pass_gate_mismatch",
            "any_reserved_v2_payload_read_before_explicit_role_authorization",
            "any_calibration_scale_threshold_support_overlap",
            "no_strict_calibration_class_separation",
            "any_condition_or_family_specific_threshold",
            "any_primary_or_replication_feedback_into_selection",
            "any_cross_split_seed_or_case_overlap",
            "any_raw_payload_or_per_case_metric_persistence",
        ],
        "limitations": [
            "contract-only artifact; no reserved v2 fixture or metric value is read",
            "the passing development package admits a procedure but no development numeric candidate",
            "calibration, primary, and replication each require separate guarded implementations and explicit authorization",
            "passing this contract is not calibration, held-out, replication, model, or scientific evidence",
        ],
    }


def validate_known_geometry_v2_preregistration_spec(
    payload: dict[str, Any],
    *,
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    development_plan: dict[str, Any] | None = None,
    development_summary: dict[str, Any] | None = None,
    external_file_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_known_geometry_v2_preregistration_spec(
            redesign_spec=redesign_spec,
            v1_protocol=v1_protocol,
            v1_analysis_spec=v1_analysis_spec,
            formal_metric_protocol=formal_metric_protocol,
            development_plan=development_plan,
            development_summary=development_summary,
            external_file_hashes=external_file_hashes,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_or_development_binding_error:{type(error).__name__}")
    if payload.get("schema_version") != V2_PREREGISTRATION_SCHEMA_VERSION:
        errors.append("invalid_v2_preregistration_schema_version")
    if payload.get("preregistration_spec_id") != V2_PREREGISTRATION_SPEC_ID:
        errors.append("invalid_v2_preregistration_spec_id")
    if payload.get("evidence_class") != V2_PREREGISTRATION_EVIDENCE_CLASS:
        errors.append("invalid_v2_preregistration_evidence_class")
    if payload.get("claim_classification") != V2_PREREGISTRATION_CLAIM_CLASSIFICATION:
        errors.append("invalid_v2_preregistration_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    stage_scope = payload.get("stage_scope")
    if (
        not isinstance(stage_scope, dict)
        or stage_scope.get("contract_only") is not True
        or any(
            stage_scope.get(field) is not False
            for field in (
                "reserved_v2_payloads_read",
                "calibration_payloads_read",
                "primary_payloads_read",
                "replication_payloads_read",
                "numeric_scale_selected",
                "numeric_threshold_selected",
                "v2_calibration_authorized",
                "v2_primary_evaluation_authorized",
                "v2_replication_authorized",
            )
        )
    ):
        errors.append("stage2f3_must_remain_contract_only_and_execution_blocked")
    prohibited = sorted(
        PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.intersection(_iter_field_names(payload))
    )
    if prohibited:
        errors.append("v2_preregistration_contains_result_or_payload_fields")
    try:
        calibration = payload["calibration_contract"]
        if calibration["support"]["cluster_count_per_family"] != 32:
            errors.append("calibration_cluster_count_mismatch")
        if calibration["scale_fit"]["cluster_index_range"] != {
            "first": 0,
            "last": 15,
            "count": 16,
        }:
            errors.append("calibration_scale_partition_mismatch")
        if calibration["threshold_fit"]["cluster_index_range"] != {
            "first": 16,
            "last": 31,
            "count": 16,
        }:
            errors.append("calibration_threshold_partition_mismatch")
        if (
            set(_cluster_values(calibration["scale_fit"]["cluster_index_range"]))
            & set(_cluster_values(calibration["threshold_fit"]["cluster_index_range"]))
        ):
            errors.append("calibration_scale_threshold_overlap")
        if calibration["support"]["workload"]["case_count"] != 2304:
            errors.append("calibration_workload_mismatch")
        if calibration["support"]["workload"]["pair_observation_count"] != 212736:
            errors.append("calibration_pair_count_mismatch")
        if payload["primary_evaluation_contract"]["support"]["workload"]["case_count"] != 1152:
            errors.append("primary_workload_mismatch")
        if payload["replication_contract"]["support"]["workload"]["case_count"] != 1152:
            errors.append("replication_workload_mismatch")
    except (KeyError, TypeError):
        errors.append("invalid_v2_split_or_workload_contract")
    try:
        seed_sets: list[set[int]] = []
        for role_key in (
            ("calibration_contract", "support"),
            ("primary_evaluation_contract", "support"),
            ("replication_contract", "support"),
        ):
            support = payload[role_key[0]][role_key[1]]
            for namespace in SEED_NAMESPACES:
                values = _seed_values(support["seed_namespaces"][namespace])
                seed_sets.append(set(values))
        for index, seed_set in enumerate(seed_sets):
            if any(seed_set.intersection(other) for other in seed_sets[index + 1 :]):
                errors.append("reserved_v2_seed_namespace_overlap")
                break
    except (KeyError, TypeError):
        errors.append("invalid_reserved_v2_seed_contract")
    actual_sha256 = canonical_json_sha256(payload)
    expected_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and actual_sha256 != expected_sha256:
        errors.append("v2_preregistration_does_not_match_frozen_builder")
    if actual_sha256 != V2_PREREGISTRATION_SPEC_CANONICAL_SHA256:
        errors.append("v2_preregistration_canonical_sha256_mismatch")
    return {
        "schema_version": V2_PREREGISTRATION_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRECALIBRATION_HELDOUT_PREREGISTRATION_VALIDATION",
        "claim_classification": V2_PREREGISTRATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "preregistration_spec_id": payload.get("preregistration_spec_id"),
        "expected_preregistration_spec_sha256": expected_sha256,
        "actual_preregistration_spec_sha256": actual_sha256,
        "development_package_revalidated": development_summary is not None,
        "development_summary_canonical_sha256": DEVELOPMENT_SUMMARY_CANONICAL_SHA256,
        "v2_preregistration_ready": not errors,
        "reserved_v2_payloads_read": False,
        "calibration_payloads_read": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "numeric_scale_selected": False,
        "numeric_threshold_selected": False,
        "v2_calibration_authorized": False,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_step": "implement_guarded_v2_calibration_runner_without_execution",
        "limitations": [
            "validates the frozen v2 procedure and lineage bindings without reading reserved support",
            "does not authorize or execute calibration, held-out evaluation, replication, or model inference",
        ],
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _load_external_development_evidence(
    *,
    repo_root: Path,
    plan_dir: Path,
    report_dir: Path,
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    plan_validation = validate_known_geometry_v2_development_plan_package(
        plan_dir,
        repo_root=repo_root,
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
    )
    if not plan_validation["valid"]:
        raise ValueError("development plan package validation failed")
    plan = load_json_object(plan_dir.resolve() / DEVELOPMENT_PLAN_FILENAME)
    report_validation = validate_development_sensitivity_package(
        report_dir,
        repo_root=repo_root,
        plan=plan,
    )
    if not report_validation["valid"]:
        raise ValueError("development result package validation failed")
    summary = load_json_object(report_dir.resolve() / DEVELOPMENT_SUMMARY_FILENAME)
    return (
        plan,
        summary,
        {
            DEVELOPMENT_SUMMARY_FILENAME: _sha256_file(
                report_dir.resolve() / DEVELOPMENT_SUMMARY_FILENAME
            ),
            DEVELOPMENT_MANIFEST_FILENAME: _sha256_file(
                report_dir.resolve() / DEVELOPMENT_MANIFEST_FILENAME
            ),
        },
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the payload-free Stage 2F3 v2 calibration and held-out "
            "preregistration contract."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--spec", type=Path, default=V2_PREREGISTRATION_SPEC_PATH)
    parser.add_argument("--redesign-spec", type=Path, default=V2_REDESIGN_SPEC_PATH)
    parser.add_argument("--v1-protocol", type=Path, default=V1_PROTOCOL_PATH)
    parser.add_argument("--v1-analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)
    parser.add_argument(
        "--formal-metric-protocol",
        type=Path,
        default=FORMAL_METRIC_PROTOCOL_PATH,
    )
    parser.add_argument("--development-plan-dir", type=Path)
    parser.add_argument("--development-report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        spec = load_json_object(_resolve(repo_root, args.spec))
        redesign = load_json_object(_resolve(repo_root, args.redesign_spec))
        protocol = load_json_object(_resolve(repo_root, args.v1_protocol))
        analysis = load_json_object(_resolve(repo_root, args.v1_analysis_spec))
        formal = load_json_object(_resolve(repo_root, args.formal_metric_protocol))
        if (args.development_plan_dir is None) != (
            args.development_report_dir is None
        ):
            raise ValueError(
                "development plan and report directories must be supplied together"
            )
        plan = None
        summary = None
        file_hashes = None
        if args.development_plan_dir is not None:
            plan, summary, file_hashes = _load_external_development_evidence(
                repo_root=repo_root,
                plan_dir=args.development_plan_dir,
                report_dir=args.development_report_dir,
                redesign_spec=redesign,
                v1_protocol=protocol,
                v1_analysis_spec=analysis,
            )
        validation = validate_known_geometry_v2_preregistration_spec(
            spec,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
            development_plan=plan,
            development_summary=summary,
            external_file_hashes=file_hashes,
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": V2_PREREGISTRATION_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "PRECALIBRATION_HELDOUT_PREREGISTRATION_VALIDATION",
            "claim_classification": V2_PREREGISTRATION_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"v2_preregistration_input_error:{type(error).__name__}:{error}"],
            "development_package_revalidated": False,
            "reserved_v2_payloads_read": False,
            "calibration_payloads_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "v2_calibration_authorized": False,
            "v2_primary_evaluation_authorized": False,
            "v2_replication_authorized": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
