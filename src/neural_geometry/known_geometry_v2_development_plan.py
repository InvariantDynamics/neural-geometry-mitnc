from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_analysis_spec import ANALYSIS_SPEC_PATH
from neural_geometry.known_geometry_generator import (
    GENERATOR_CONFIGURATION,
    GENERATOR_IMPLEMENTATION_ID,
)
from neural_geometry.known_geometry_v2_redesign import (
    PROHIBITED_V2_RESULT_OR_PAYLOAD_FIELDS,
    V1_PROTOCOL_PATH,
    V2_REDESIGN_SPEC_CANONICAL_SHA256,
    V2_REDESIGN_SPEC_ID,
    V2_REDESIGN_SPEC_PATH,
    validate_known_geometry_v2_redesign_spec,
)


DEVELOPMENT_PLAN_SCHEMA_VERSION = (
    "sno.known_geometry_v2_development_sensitivity_execution_plan.v1"
)
DEVELOPMENT_PLAN_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_development_sensitivity_execution_plan_validation.v1"
)
DEVELOPMENT_PLAN_PACKAGE_MANIFEST_SCHEMA_VERSION = (
    "sno.known_geometry_v2_development_sensitivity_execution_plan_package_manifest.v1"
)
DEVELOPMENT_PLAN_PACKAGE_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_development_sensitivity_execution_plan_package_validation.v1"
)
DEVELOPMENT_PLAN_EVIDENCE_CLASS = "PRE_EXECUTION_DEVELOPMENT_SENSITIVITY_PLAN"
DEVELOPMENT_PLAN_CLAIM_CLASSIFICATION = (
    "development_execution_plan_not_measurement_calibration_or_held_out_evidence"
)
REPORT_FILENAME = "development_sensitivity_execution_plan.json"
MANIFEST_FILENAME = "report_package_manifest.json"
EXPECTED_PACKAGE_FILES = {REPORT_FILENAME, MANIFEST_FILENAME}
DEVELOPMENT_ROLE = "V2_REDESIGN_DEVELOPMENT"
FIT_ROLE = "DEVELOPMENT_FIT"
FIT_SCALE_ROLE = "DEVELOPMENT_FIT_SCALE"
FIT_THRESHOLD_ROLE = "DEVELOPMENT_FIT_THRESHOLD"
CHECK_ROLE = "DEVELOPMENT_CHECK"
SEED_NAMESPACES = (
    "latent_generation",
    "observation_noise",
    "missingness",
    "control_transform",
)
PROHIBITED_PLAN_RESULT_OR_PAYLOAD_FIELDS = PROHIBITED_V2_RESULT_OR_PAYLOAD_FIELDS.union(
    {
        "PSE_v1",
        "PS_v1",
        "actual_decision",
        "candidate_objective_table",
        "development_case_records",
        "development_metric_records",
        "development_results",
        "observer_output",
        "selected_global_scale",
        "selected_global_threshold",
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


def _seed_values(range_contract: dict[str, Any]) -> list[int]:
    first = range_contract.get("first")
    last = range_contract.get("last")
    count = range_contract.get("count")
    if (
        isinstance(first, bool)
        or not isinstance(first, int)
        or isinstance(last, bool)
        or not isinstance(last, int)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or first <= 0
        or last < first
        or count != last - first + 1
    ):
        raise ValueError("invalid development seed range")
    return list(range(first, last + 1))


def _role_contract(
    *,
    role: str,
    indices: range,
    namespace_values: dict[str, list[int]],
    allowed_use: str,
) -> dict[str, Any]:
    index_values = list(indices)
    return {
        "role": role,
        "cluster_indices": index_values,
        "cluster_count": len(index_values),
        "seed_namespaces": {
            namespace: [values[index] for index in index_values]
            for namespace, values in namespace_values.items()
        },
        "allowed_use": allowed_use,
    }


def _nuisance_cells(
    *,
    observation_noise_amplitudes: list[float],
    missing_point_counts: list[int],
    point_count: int,
    condition_count: int,
    cluster_count: int,
) -> list[dict[str, Any]]:
    fit_cluster_count = cluster_count // 2
    cells: list[dict[str, Any]] = []
    cell_index = 0
    for noise_amplitude in observation_noise_amplitudes:
        for missing_point_count in missing_point_counts:
            retained_point_count = point_count - missing_point_count
            if retained_point_count < 2:
                raise ValueError("nuisance cell retains fewer than two points")
            pair_observation_count_per_case = (
                retained_point_count * (retained_point_count - 1) // 2
            )
            case_count = condition_count * cluster_count
            fit_case_count = condition_count * fit_cluster_count
            check_case_count = case_count - fit_case_count
            cells.append(
                {
                    "cell_id": f"development_nuisance_cell_{cell_index:02d}",
                    "observation_noise_amplitude": noise_amplitude,
                    "missing_point_count": missing_point_count,
                    "input_point_count": point_count,
                    "retained_point_count": retained_point_count,
                    "pair_observation_count_per_case": pair_observation_count_per_case,
                    "case_count": case_count,
                    "fit_case_count": fit_case_count,
                    "check_case_count": check_case_count,
                    "pair_observation_count": (
                        case_count * pair_observation_count_per_case
                    ),
                    "fit_pair_observation_count": (
                        fit_case_count * pair_observation_count_per_case
                    ),
                    "check_pair_observation_count": (
                        check_case_count * pair_observation_count_per_case
                    ),
                }
            )
            cell_index += 1
    return cells


def build_known_geometry_v2_development_plan(
    *,
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    redesign_validation = validate_known_geometry_v2_redesign_spec(
        redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
    )
    if not redesign_validation["valid"]:
        raise ValueError(
            "v2 redesign validation failed: "
            + ", ".join(redesign_validation["errors"])
        )
    if canonical_json_sha256(redesign_spec) != V2_REDESIGN_SPEC_CANONICAL_SHA256:
        raise ValueError("development plan requires the frozen v2 redesign digest")

    development = redesign_spec["development_support_plan"]
    sensitivity = redesign_spec["sensitivity_design"]
    if development["role"] != DEVELOPMENT_ROLE:
        raise ValueError("unexpected v2 development role")
    cluster_count = int(development["latent_cluster_count_per_family"])
    if cluster_count != 16 or cluster_count % 2:
        raise ValueError("development plan requires exactly sixteen cluster indices")
    condition_ids = list(development["condition_ids"])
    if len(condition_ids) != 6 or len(set(condition_ids)) != len(condition_ids):
        raise ValueError("development plan requires exactly six unique conditions")

    namespace_values = {
        namespace: _seed_values(development["seed_namespaces"][namespace])
        for namespace in SEED_NAMESPACES
    }
    if any(len(values) != cluster_count for values in namespace_values.values()):
        raise ValueError("development seed namespace count mismatch")
    all_seed_sets = [set(values) for values in namespace_values.values()]
    for index, seed_set in enumerate(all_seed_sets):
        if any(seed_set.intersection(other) for other in all_seed_sets[index + 1 :]):
            raise ValueError("development seed namespaces overlap")

    fit = _role_contract(
        role=FIT_ROLE,
        indices=range(0, 8),
        namespace_values=namespace_values,
        allowed_use="candidate_fitting_only",
    )
    fit_scale = _role_contract(
        role=FIT_SCALE_ROLE,
        indices=range(0, 4),
        namespace_values=namespace_values,
        allowed_use="one_global_PS_v1_scale_fit_only",
    )
    fit_threshold = _role_contract(
        role=FIT_THRESHOLD_ROLE,
        indices=range(4, 8),
        namespace_values=namespace_values,
        allowed_use="one_global_max_margin_midpoint_threshold_fit_only",
    )
    check = _role_contract(
        role=CHECK_ROLE,
        indices=range(8, 16),
        namespace_values=namespace_values,
        allowed_use="fixed_candidate_gate_evaluation_only",
    )

    point_count = int(GENERATOR_CONFIGURATION["point_count"])
    noise_amplitudes = list(sensitivity["observation_noise_amplitudes"])
    missing_counts = list(sensitivity["missing_point_counts"])
    cells = _nuisance_cells(
        observation_noise_amplitudes=noise_amplitudes,
        missing_point_counts=missing_counts,
        point_count=point_count,
        condition_count=len(condition_ids),
        cluster_count=cluster_count,
    )
    total_case_count = sum(cell["case_count"] for cell in cells)
    total_fit_case_count = sum(cell["fit_case_count"] for cell in cells)
    total_check_case_count = sum(cell["check_case_count"] for cell in cells)
    total_pair_observation_count = sum(
        cell["pair_observation_count"] for cell in cells
    )
    total_fit_pair_observation_count = sum(
        cell["fit_pair_observation_count"] for cell in cells
    )
    total_check_pair_observation_count = sum(
        cell["check_pair_observation_count"] for cell in cells
    )
    identity = {
        "redesign_spec_canonical_sha256": V2_REDESIGN_SPEC_CANONICAL_SHA256,
        "development_role": DEVELOPMENT_ROLE,
        "fit_cluster_indices": fit["cluster_indices"],
        "fit_scale_cluster_indices": fit_scale["cluster_indices"],
        "fit_threshold_cluster_indices": fit_threshold["cluster_indices"],
        "check_cluster_indices": check["cluster_indices"],
        "nuisance_cells": cells,
        "candidate_rule": "one_global_max_margin_midpoint_across_all_fit_cells",
    }
    plan_id = "known_geometry_v2_development_sensitivity_execution_plan_v1_" + (
        canonical_json_sha256(identity)[:20]
    )

    return {
        "schema_version": DEVELOPMENT_PLAN_SCHEMA_VERSION,
        "development_plan_id": plan_id,
        "evidence_class": DEVELOPMENT_PLAN_EVIDENCE_CLASS,
        "claim_classification": DEVELOPMENT_PLAN_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "model_inference_required": False,
        "development_payloads_generated": False,
        "development_measurements_executed": False,
        "redesign_binding": {
            "redesign_spec_id": V2_REDESIGN_SPEC_ID,
            "canonical_sha256": V2_REDESIGN_SPEC_CANONICAL_SHA256,
        },
        "v1_quarantine": {
            "primary_evaluation_id": redesign_spec["v1_source_bindings"][
                "primary_evaluation"
            ]["primary_evaluation_id"],
            "primary_evaluation_canonical_sha256": redesign_spec[
                "v1_source_bindings"
            ]["primary_evaluation"]["canonical_sha256"],
            "v1_primary_payloads_read": False,
            "v1_primary_reexecution": "forbidden",
            "v1_primary_metric_value_use_for_selection": "forbidden",
            "v1_replication_execution": "forbidden",
        },
        "stage_scope": {
            "stage_id": "stage2f1_known_geometry_v2_development_execution_plan",
            "plan_only": True,
            "plan_package_write_authorized": True,
            "development_execution_authorized": False,
            "development_payload_generation_authorized": False,
            "v2_calibration_authorized": False,
            "v2_primary_evaluation_authorized": False,
            "v2_replication_authorized": False,
            "numeric_scale_selected": False,
            "numeric_threshold_selected": False,
        },
        "generator_binding": {
            "generator_implementation_id": GENERATOR_IMPLEMENTATION_ID,
            "generator_configuration_canonical_sha256": canonical_json_sha256(
                GENERATOR_CONFIGURATION
            ),
            "point_count": point_count,
            "coordinate_dimension": GENERATOR_CONFIGURATION["coordinate_dimension"],
            "only_planned_nuisance_overrides": [
                "observation_noise_amplitude",
                "missing_point_count",
            ],
            "payload_materialization": "future_explicitly_authorized_execution_only",
            "payload_lifetime": "in_memory_until_digest_and_summary_persistence",
            "raw_coordinates_or_observed_frames_persisted": False,
        },
        "development_population": {
            "role": DEVELOPMENT_ROLE,
            "families": list(development["families"]),
            "condition_ids": condition_ids,
            "condition_count": len(condition_ids),
            "cluster_index_count": cluster_count,
            "matched_conditions_remain_with_latent_cluster": True,
            "internal_split": {
                "fit": fit,
                "fit_subroles": [fit_scale, fit_threshold],
                "check": check,
                "fit_check_seed_overlap": "forbidden",
                "fit_check_case_overlap": "forbidden",
                "check_feedback_into_candidate_fit": "forbidden",
            },
        },
        "nuisance_matrix": {
            "observation_noise_amplitudes": noise_amplitudes,
            "missing_point_counts": missing_counts,
            "cell_count": len(cells),
            "cells": cells,
        },
        "workload_totals": {
            "case_count": total_case_count,
            "fit_case_count": total_fit_case_count,
            "check_case_count": total_check_case_count,
            "pair_observation_count": total_pair_observation_count,
            "fit_pair_observation_count": total_fit_pair_observation_count,
            "check_pair_observation_count": total_check_pair_observation_count,
            "scale_fit_case_count": 2 * 4 * len(cells),
            "threshold_fit_case_count": 5 * 4 * len(cells),
            "check_threshold_eligible_case_count": 5 * 8 * len(cells),
        },
        "analysis_plan": {
            "observer_id": "observed_pairwise_distance",
            "primary_metric_id": "PS_v1",
            "companion_audit_metric_id": "PSE_v1",
            "scale_fit": {
                "support_role": FIT_SCALE_ROLE,
                "support_conditions": ["cycle_identity", "line_identity"],
                "pooling": "all_nuisance_cells_and_pilot_families",
                "estimator": "sum(d_M*d_F)/sum(d_F^2)",
                "scope": "one_global_scale_across_all_fit_cells_and_pilot_families",
            },
            "threshold_fit": {
                "support_role": FIT_THRESHOLD_ROLE,
                "eligible_expected_decisions": ["PRESERVE", "REJECT"],
                "out_of_library_handling": "ABSTAIN_before_threshold_application",
                "pooling": "all_nuisance_cells_and_pilot_families",
                "rule": (
                    "midpoint_of_maximum_reject_PS_v1_and_minimum_preserve_PS_v1_"
                    "when_strictly_separated"
                ),
                "scope": "one_global_threshold_across_all_fit_cells_and_conditions",
                "condition_or_family_specific_thresholds": "forbidden",
            },
            "check_gate": {
                "support_role": CHECK_ROLE,
                "candidate_refit": "forbidden",
                "required_exact_decisions_in_every_nuisance_cell": True,
                "primary_endpoint": "minimum_two_sided_class_margin",
                "required_primary_endpoint_relation": "strictly_greater_than_zero",
                "check_failure_action": "stop_global_threshold_v2_path_and_preserve_outputs",
            },
            "diagnostic_only_ablations": [
                "observed_score_candidate_v1_replay",
                "one_scale_per_family",
            ],
            "diagnostic_ablation_promotion_eligibility": "none",
        },
        "future_execution_artifact_contract": {
            "location": "outside_git",
            "exact_file_set": [
                "development_sensitivity_summary.json",
                "report_package_manifest.json",
            ],
            "summary_required_fields": [
                "schema_version",
                "development_execution_id",
                "development_plan_binding",
                "generator_binding",
                "fit_support_digest",
                "check_support_digest",
                "global_scale_candidate",
                "global_threshold_candidate",
                "nuisance_cell_summaries",
                "minimum_two_sided_class_margin",
                "exact_control_decisions_passed",
                "diagnostic_ablation_summaries",
                "outcome_status",
                "limitations",
            ],
            "raw_coordinates_or_observed_frames_persisted": False,
            "per_case_metric_rows_persisted": False,
            "digest_and_aggregate_summary_only": True,
            "failure_preservation": "required",
            "retry_after_failed_check": "forbidden_without_new_preregistered_contract",
        },
        "execution_authorization_gate": {
            "current_stage_authorizes_execution": False,
            "future_runner_requires_explicit_authorization_flag": True,
            "required_flag": "--authorize-v2-development-sensitivity-execution",
            "authorized_input_role": DEVELOPMENT_ROLE,
            "prohibited_input_roles": [
                "CALIBRATION",
                "PRIMARY_EVALUATION",
                "REPLICATION",
            ],
            "reserved_v2_split_payload_access": "forbidden",
            "next_step": "explicitly_authorized_v2_development_sensitivity_execution",
        },
        "stop_conditions": [
            "any_fit_check_case_or_seed_overlap",
            "any_reserved_v2_or_v1_payload_access",
            "any_check_feedback_into_scale_or_threshold_fit",
            "no_strict_fit_class_separation",
            "any_check_nuisance_cell_fails_exact_control_decisions",
            "any_check_nuisance_cell_has_nonpositive_two_sided_margin",
            "any_condition_or_family_label_used_at_decision_time",
            "any_raw_coordinate_observed_frame_or_per_case_metric_persistence",
        ],
        "limitations": [
            "plan-only artifact; no development fixture, metric, scale, threshold, or decision has been produced",
            "fit and check are internal development roles and provide no calibration, held-out, replication, model, or scientific evidence",
            "the future execution must be separately authorized and must preserve failures without retry or check-set refitting",
        ],
    }


def validate_known_geometry_v2_development_plan(
    payload: dict[str, Any],
    *,
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_known_geometry_v2_development_plan(
            redesign_spec=redesign_spec,
            v1_protocol=v1_protocol,
            v1_analysis_spec=v1_analysis_spec,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_binding_error:{type(error).__name__}")

    if payload.get("schema_version") != DEVELOPMENT_PLAN_SCHEMA_VERSION:
        errors.append("invalid_development_plan_schema_version")
    if payload.get("evidence_class") != DEVELOPMENT_PLAN_EVIDENCE_CLASS:
        errors.append("invalid_development_plan_evidence_class")
    if payload.get("claim_classification") != DEVELOPMENT_PLAN_CLAIM_CLASSIFICATION:
        errors.append("invalid_development_plan_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if payload.get("development_payloads_generated") is not False:
        errors.append("development_payloads_must_not_be_generated")
    if payload.get("development_measurements_executed") is not False:
        errors.append("development_measurements_must_not_be_executed")

    stage_scope = payload.get("stage_scope")
    if (
        not isinstance(stage_scope, dict)
        or stage_scope.get("plan_only") is not True
        or stage_scope.get("plan_package_write_authorized") is not True
        or any(
            stage_scope.get(field) is not False
            for field in (
                "development_execution_authorized",
                "development_payload_generation_authorized",
                "v2_calibration_authorized",
                "v2_primary_evaluation_authorized",
                "v2_replication_authorized",
                "numeric_scale_selected",
                "numeric_threshold_selected",
            )
        )
    ):
        errors.append("stage2f1_must_remain_plan_only_and_execution_blocked")

    execution_gate = payload.get("execution_authorization_gate")
    if (
        not isinstance(execution_gate, dict)
        or execution_gate.get("current_stage_authorizes_execution") is not False
        or execution_gate.get("future_runner_requires_explicit_authorization_flag")
        is not True
        or execution_gate.get("reserved_v2_split_payload_access") != "forbidden"
    ):
        errors.append("development_execution_authorization_gate_mismatch")

    try:
        internal_split = payload["development_population"]["internal_split"]
        fit = internal_split["fit"]
        fit_subroles = internal_split["fit_subroles"]
        check = internal_split["check"]
        if fit["cluster_indices"] != list(range(0, 8)):
            errors.append("development_fit_cluster_indices_mismatch")
        if [role["cluster_indices"] for role in fit_subroles] != [
            list(range(0, 4)),
            list(range(4, 8)),
        ]:
            errors.append("development_fit_subrole_indices_mismatch")
        if check["cluster_indices"] != list(range(8, 16)):
            errors.append("development_check_cluster_indices_mismatch")
        fit_seeds = {
            seed for values in fit["seed_namespaces"].values() for seed in values
        }
        check_seeds = {
            seed for values in check["seed_namespaces"].values() for seed in values
        }
        if fit_seeds.intersection(check_seeds):
            errors.append("development_fit_check_seed_overlap")
    except (KeyError, TypeError):
        errors.append("invalid_development_internal_split")

    try:
        cells = payload["nuisance_matrix"]["cells"]
        totals = payload["workload_totals"]
        if len(cells) != 12 or payload["nuisance_matrix"]["cell_count"] != 12:
            errors.append("development_nuisance_cell_count_mismatch")
        if (
            totals["case_count"] != 1152
            or totals["fit_case_count"] != 576
            or totals["check_case_count"] != 576
            or totals["pair_observation_count"] != 106368
            or totals["fit_pair_observation_count"] != 53184
            or totals["check_pair_observation_count"] != 53184
            or totals["scale_fit_case_count"] != 96
            or totals["threshold_fit_case_count"] != 240
            or totals["check_threshold_eligible_case_count"] != 480
        ):
            errors.append("development_workload_totals_mismatch")
    except (KeyError, TypeError):
        errors.append("invalid_development_workload_contract")

    prohibited = sorted(
        PROHIBITED_PLAN_RESULT_OR_PAYLOAD_FIELDS.intersection(
            _iter_field_names(payload)
        )
    )
    if prohibited:
        errors.append("development_plan_contains_result_or_payload_fields")

    actual_sha256 = canonical_json_sha256(payload)
    expected_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and actual_sha256 != expected_sha256:
        errors.append("development_plan_does_not_match_frozen_builder")

    return {
        "schema_version": DEVELOPMENT_PLAN_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRE_EXECUTION_DEVELOPMENT_PLAN_VALIDATION",
        "claim_classification": DEVELOPMENT_PLAN_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "development_plan_id": payload.get("development_plan_id"),
        "expected_development_plan_sha256": expected_sha256,
        "actual_development_plan_sha256": actual_sha256,
        "development_execution_plan_ready": not errors,
        "development_execution_authorized": False,
        "execution_requires_explicit_authorization": True,
        "development_payloads_generated": False,
        "development_measurements_executed": False,
        "v1_primary_payloads_read": False,
        "reserved_v2_split_payloads_read": False,
        "v2_calibration_authorized": False,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_step": (
            payload.get("execution_authorization_gate", {}).get("next_step")
            if isinstance(payload.get("execution_authorization_gate"), dict)
            else None
        ),
        "limitations": [
            "validates a deterministic outside-Git execution plan only",
            "does not generate development fixtures or select a numeric scale or threshold",
        ],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_package_manifest(plan_path: Path, plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": DEVELOPMENT_PLAN_PACKAGE_MANIFEST_SCHEMA_VERSION,
        "evidence_class": DEVELOPMENT_PLAN_EVIDENCE_CLASS,
        "claim_classification": DEVELOPMENT_PLAN_CLAIM_CLASSIFICATION,
        "development_plan_id": plan["development_plan_id"],
        "development_plan_canonical_sha256": canonical_json_sha256(plan),
        "redesign_binding": plan["redesign_binding"],
        "exact_file_set": sorted(EXPECTED_PACKAGE_FILES),
        "files": [{"path": REPORT_FILENAME, "sha256": _sha256_file(plan_path)}],
        "development_payloads_generated": False,
        "development_execution_authorized": False,
        "scientific_claim_ready": False,
    }


def _validate_output_dir(*, output_dir: Path, repo_root: Path) -> Path:
    declared_output = output_dir.expanduser()
    if declared_output.is_symlink():
        raise ValueError("development plan output directory must not be a symlink")
    resolved_output = declared_output.resolve()
    assert_path_outside_repo(resolved_output, repo_root.resolve())
    if resolved_output.exists():
        if not resolved_output.is_dir():
            raise ValueError("development plan output path must be a directory")
        if any(resolved_output.iterdir()):
            raise ValueError("development plan output directory must be absent or empty")
    else:
        resolved_output.mkdir(parents=True)
    return resolved_output


def write_known_geometry_v2_development_plan_package(
    *,
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
) -> dict[str, str]:
    resolved_output = _validate_output_dir(output_dir=output_dir, repo_root=repo_root)
    plan = build_known_geometry_v2_development_plan(
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
    )
    validation = validate_known_geometry_v2_development_plan(
        plan,
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
    )
    if not validation["valid"]:
        raise ValueError(
            "development plan validation failed: "
            + ", ".join(validation["errors"])
        )
    plan_path = resolved_output / REPORT_FILENAME
    write_json_object(plan_path, plan)
    manifest_path = resolved_output / MANIFEST_FILENAME
    write_json_object(manifest_path, build_package_manifest(plan_path, plan))
    return {
        "report_dir": str(resolved_output),
        "plan": str(plan_path),
        "manifest": str(manifest_path),
    }


def validate_known_geometry_v2_development_plan_package(
    report_dir: Path,
    *,
    repo_root: Path,
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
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
    plan: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            plan = load_json_object(resolved_dir / REPORT_FILENAME)
            manifest = load_json_object(resolved_dir / MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"package_json_load_error:{type(error).__name__}")
    plan_validation = (
        validate_known_geometry_v2_development_plan(
            plan,
            redesign_spec=redesign_spec,
            v1_protocol=v1_protocol,
            v1_analysis_spec=v1_analysis_spec,
        )
        if plan
        else {"valid": False, "errors": ["missing_development_plan"]}
    )
    if not plan_validation["valid"]:
        errors.extend(f"plan:{error}" for error in plan_validation["errors"])
    if manifest:
        if manifest.get("schema_version") != (
            DEVELOPMENT_PLAN_PACKAGE_MANIFEST_SCHEMA_VERSION
        ):
            errors.append("invalid_package_manifest_schema_version")
        if manifest.get("exact_file_set") != sorted(EXPECTED_PACKAGE_FILES):
            errors.append("manifest_exact_file_set_mismatch")
        expected_manifest = build_package_manifest(
            resolved_dir / REPORT_FILENAME,
            plan,
        )
        if canonical_json_sha256(manifest) != canonical_json_sha256(expected_manifest):
            errors.append("package_manifest_does_not_match_plan")
    return {
        "schema_version": DEVELOPMENT_PLAN_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRE_EXECUTION_DEVELOPMENT_PLAN_PACKAGE_CHECK",
        "claim_classification": DEVELOPMENT_PLAN_CLAIM_CLASSIFICATION,
        "report_dir": str(resolved_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "development_plan_id": plan.get("development_plan_id"),
        "development_plan_canonical_sha256": (
            canonical_json_sha256(plan) if plan else None
        ),
        "development_execution_plan_ready": not errors,
        "development_execution_authorized": False,
        "execution_requires_explicit_authorization": True,
        "development_payloads_generated": False,
        "development_measurements_executed": False,
        "v1_primary_payloads_read": False,
        "reserved_v2_split_payloads_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_step": (
            plan.get("execution_authorization_gate", {}).get("next_step")
            if isinstance(plan.get("execution_authorization_gate"), dict)
            else None
        ),
        "limitations": [
            "validates the exact two-file outside-Git plan package",
            "does not generate development fixtures or execute any measurement",
        ],
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _load_inputs(
    *,
    repo_root: Path,
    redesign_spec_path: Path,
    v1_protocol_path: Path,
    v1_analysis_spec_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return (
        load_json_object(_resolve(repo_root, redesign_spec_path)),
        load_json_object(_resolve(repo_root, v1_protocol_path)),
        load_json_object(_resolve(repo_root, v1_analysis_spec_path)),
    )


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--redesign-spec", type=Path, default=V2_REDESIGN_SPEC_PATH)
    parser.add_argument("--v1-protocol", type=Path, default=V1_PROTOCOL_PATH)
    parser.add_argument("--v1-analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Write the Stage 2F1 outside-Git development-sensitivity execution plan "
            "without generating development fixtures."
        )
    )
    _add_input_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        redesign, protocol, analysis = _load_inputs(
            repo_root=repo_root,
            redesign_spec_path=args.redesign_spec,
            v1_protocol_path=args.v1_protocol,
            v1_analysis_spec_path=args.v1_analysis_spec,
        )
        paths = write_known_geometry_v2_development_plan_package(
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            output_dir=args.output_dir,
            repo_root=repo_root,
        )
        validation = validate_known_geometry_v2_development_plan_package(
            Path(paths["report_dir"]),
            repo_root=repo_root,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        emit_validation_result(
            {
                "schema_version": "sno.known_geometry_v2_development_plan_write.v1",
                "valid": False,
                "errors": [f"development_plan_write_error:{type(error).__name__}:{error}"],
                "development_payloads_generated": False,
                "development_measurements_executed": False,
                "development_execution_authorized": False,
                "scientific_claim_ready": False,
            }
        )
        return
    emit_validation_result(
        {
            "schema_version": "sno.known_geometry_v2_development_plan_write.v1",
            "valid": validation["valid"],
            "errors": validation["errors"],
            "paths": paths,
            "validation": validation,
            "development_payloads_generated": False,
            "development_measurements_executed": False,
            "development_execution_authorized": False,
            "scientific_claim_ready": False,
        }
    )


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the deterministic Stage 2F1 plan in memory, or validate an "
            "existing outside-Git plan package."
        )
    )
    _add_input_arguments(parser)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        redesign, protocol, analysis = _load_inputs(
            repo_root=repo_root,
            redesign_spec_path=args.redesign_spec,
            v1_protocol_path=args.v1_protocol,
            v1_analysis_spec_path=args.v1_analysis_spec,
        )
        if args.report_dir is None:
            plan = build_known_geometry_v2_development_plan(
                redesign_spec=redesign,
                v1_protocol=protocol,
                v1_analysis_spec=analysis,
            )
            validation = validate_known_geometry_v2_development_plan(
                plan,
                redesign_spec=redesign,
                v1_protocol=protocol,
                v1_analysis_spec=analysis,
            )
        else:
            validation = validate_known_geometry_v2_development_plan_package(
                args.report_dir,
                repo_root=repo_root,
                redesign_spec=redesign,
                v1_protocol=protocol,
                v1_analysis_spec=analysis,
            )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": DEVELOPMENT_PLAN_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "PRE_EXECUTION_DEVELOPMENT_PLAN_VALIDATION",
            "claim_classification": DEVELOPMENT_PLAN_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"development_plan_input_error:{type(error).__name__}:{error}"],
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
