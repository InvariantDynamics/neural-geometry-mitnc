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
from neural_geometry.known_geometry_stage2g_preregistration import SEED_NAMESPACES
from neural_geometry.known_geometry_stage2g_v2_analysis_spec import (
    OOD_ALPHA,
    TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES,
)
from neural_geometry.known_geometry_stage2g_v2_generator import (
    FRAME_TRANSFORMS,
    MISSING_POINT_COUNTS,
    OBSERVATION_NOISE_AMPLITUDES,
    OUT_OF_LIBRARY_FAMILY,
    RECOGNITION_FAMILIES,
)
from neural_geometry.known_geometry_stage2g_v3_analysis_spec import (
    V3_ANALYSIS_SPEC_CANONICAL_SHA256,
    V3_ANALYSIS_SPEC_ID,
    V3_ANALYSIS_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_generator import (
    V3_GENERATOR_SPEC_CANONICAL_SHA256,
    V3_GENERATOR_SPEC_ID,
    V3_GENERATOR_SPEC_PATH,
    reserved_case_seed_map,
)
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_ID,
    CONTRACT_PATH,
    ELIGIBLE_OOD_FEATURE_IDS,
)


PLAN_SCHEMA_VERSION = "sno.known_geometry_stage2g_v3_development_execution_plan.v1"
PLAN_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_development_execution_plan_validation.v1"
)
PLAN_MANIFEST_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_development_execution_plan_manifest.v1"
)
PLAN_PACKAGE_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_development_execution_plan_package_validation.v1"
)
PLAN_EVIDENCE_CLASS = "PRE_EXECUTION_STAGE2G_V3_DEVELOPMENT_PLAN"
PLAN_CLAIM_CLASSIFICATION = (
    "stage2g_v3_development_plan_not_execution_calibration_heldout_model_or_scientific_evidence"
)
PLAN_FILENAME = "stage2g_v3_development_execution_plan.json"
MANIFEST_FILENAME = "report_package_manifest.json"
EXPECTED_PACKAGE_FILES = {PLAN_FILENAME, MANIFEST_FILENAME}
DEVELOPMENT_ROLE = "V3_SUCCESSOR_DEVELOPMENT"
REFERENCE_FIT_ROLE = "V3_DEVELOPMENT_REFERENCE_FIT"
CANDIDATE_SELECTION_ROLE = "V3_DEVELOPMENT_CANDIDATE_SELECTION"
CHECK_ROLE = "V3_DEVELOPMENT_CHECK"
AUTHORIZATION_FLAG = "--authorize-stage2g-v3-development-execution"

PROHIBITED_PLAN_FIELDS = {
    "activation",
    "audit_target_payload",
    "calibration_result",
    "candidate_results",
    "case_rows",
    "coordinates",
    "development_result",
    "hidden_state",
    "logit",
    "metric_value",
    "model_id",
    "model_key",
    "observed_frame_payload",
    "per_case_result",
    "primary_result",
    "raw_payload",
    "replication_result",
    "selected_LGD_v1_radius",
    "selected_OOD_cutoff",
    "selected_PS_v1_scale",
    "selected_topology_tolerance",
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


def _validate_upstream(
    *,
    successor_contract: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
) -> None:
    expected = (
        (CONTRACT_ID, CONTRACT_CANONICAL_SHA256),
        (V3_GENERATOR_SPEC_ID, V3_GENERATOR_SPEC_CANONICAL_SHA256),
        (V3_ANALYSIS_SPEC_ID, V3_ANALYSIS_SPEC_CANONICAL_SHA256),
    )
    actual = (
        (
            successor_contract.get("successor_contract_id"),
            canonical_json_sha256(successor_contract),
        ),
        (
            generator_spec.get("generator_spec_id"),
            canonical_json_sha256(generator_spec),
        ),
        (
            analysis_spec.get("analysis_spec_id"),
            canonical_json_sha256(analysis_spec),
        ),
    )
    if actual != expected:
        raise ValueError("Stage 2G v3 development plan upstream digest mismatch")


def _subrole(
    successor_contract: dict[str, Any],
    *,
    role: str,
    cluster_indices: range,
    allowed_use: str,
) -> dict[str, Any]:
    indices = list(cluster_indices)
    return {
        "role": role,
        "cluster_indices": indices,
        "cluster_count": len(indices),
        "seed_namespaces": {
            namespace: [
                reserved_case_seed_map(
                    successor_contract,
                    split_role=DEVELOPMENT_ROLE,
                    cluster_index=index,
                )[namespace]
                for index in indices
            ]
            for namespace in SEED_NAMESPACES
        },
        "allowed_use": allowed_use,
    }


def _nuisance_cells() -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    cases_per_cluster = (
        len(RECOGNITION_FAMILIES) * len(FRAME_TRANSFORMS)
        + len(RECOGNITION_FAMILIES)
        + 1
    )
    for cell_index, (noise, missing) in enumerate(
        (noise, missing)
        for noise in OBSERVATION_NOISE_AMPLITUDES
        for missing in MISSING_POINT_COUNTS
    ):
        cells.append(
            {
                "cell_id": f"noise_{str(noise).replace('.', '_')}_missing_{missing}",
                "cell_index": cell_index,
                "observation_noise_amplitude": noise,
                "missing_point_count": missing,
                "cases_per_cluster": cases_per_cluster,
                "reference_fit_case_count": cases_per_cluster * 4,
                "candidate_selection_case_count": cases_per_cluster * 4,
                "check_case_count": cases_per_cluster * 8,
                "case_count": cases_per_cluster * 16,
            }
        )
    return cells


def build_stage2g_v3_development_plan(
    *,
    successor_contract: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    _validate_upstream(
        successor_contract=successor_contract,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
    )
    reservation = successor_contract["fresh_split_reservations"][DEVELOPMENT_ROLE]
    if (
        reservation.get("cluster_count_per_family") != 16
        or reservation.get("reservation_only") is not True
        or reservation.get("support_generation_authorized") is not False
    ):
        raise ValueError("Stage 2G v3 development reservation mismatch")

    reference_fit = _subrole(
        successor_contract,
        role=REFERENCE_FIT_ROLE,
        cluster_indices=range(0, 4),
        allowed_use=(
            "provisional_development_only_PS_scale_LGD_radius_and_frozen_nine_feature_OOD_reference_fit"
        ),
    )
    candidate_selection = _subrole(
        successor_contract,
        role=CANDIDATE_SELECTION_ROLE,
        cluster_indices=range(4, 8),
        allowed_use=(
            "candidate_ranking_and_provisional_development_only_conformal_cutoff_fit"
        ),
    )
    check = _subrole(
        successor_contract,
        role=CHECK_ROLE,
        cluster_indices=range(8, 16),
        allowed_use="fixed_candidate_gate_evaluation_without_refit",
    )
    seed_sets = [
        {
            seed
            for namespace_values in subrole["seed_namespaces"].values()
            for seed in namespace_values
        }
        for subrole in (reference_fit, candidate_selection, check)
    ]
    if any(
        left.intersection(right)
        for index, left in enumerate(seed_sets)
        for right in seed_sets[index + 1 :]
    ):
        raise ValueError("Stage 2G v3 development subrole seed overlap")

    workload = generator_spec["reserved_workload_contract"]
    if workload.get("total_case_count_per_role") != 4224 or (
        workload.get("role_ids", [None])[0] != DEVELOPMENT_ROLE
    ):
        raise ValueError("Stage 2G v3 generator workload binding mismatch")
    cells = _nuisance_cells()
    identity = {
        "analysis_spec_sha256": V3_ANALYSIS_SPEC_CANONICAL_SHA256,
        "development_role": DEVELOPMENT_ROLE,
        "reference_fit_clusters": reference_fit["cluster_indices"],
        "candidate_selection_clusters": candidate_selection["cluster_indices"],
        "check_clusters": check["cluster_indices"],
        "candidate_grid": list(TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES),
        "eligible_OOD_feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
        "nuisance_cells": cells,
    }
    plan_id = "known_geometry_stage2g_v3_development_execution_plan_v1_" + (
        canonical_json_sha256(identity)[:20]
    )
    return {
        "schema_version": PLAN_SCHEMA_VERSION,
        "development_plan_id": plan_id,
        "evidence_class": PLAN_EVIDENCE_CLASS,
        "claim_classification": PLAN_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_bindings": {
            "successor_contract": {
                "artifact_id": CONTRACT_ID,
                "canonical_sha256": CONTRACT_CANONICAL_SHA256,
            },
            "generator": {
                "artifact_id": V3_GENERATOR_SPEC_ID,
                "canonical_sha256": V3_GENERATOR_SPEC_CANONICAL_SHA256,
            },
            "analysis": {
                "artifact_id": V3_ANALYSIS_SPEC_ID,
                "canonical_sha256": V3_ANALYSIS_SPEC_CANONICAL_SHA256,
            },
        },
        "stage_scope": {
            "stage_id": "stage2g_v3_development_execution_plan_and_runner",
            "plan_only": True,
            "plan_package_write_authorized": True,
            "development_execution_authorized": False,
            "reserved_support_generation_authorized": False,
            "numeric_parameter_selection_authorized": False,
            "metric_training_authorized": False,
            "calibration_authorized": False,
            "primary_authorized": False,
            "replication_authorized": False,
            "model_inference_authorized": False,
        },
        "development_population": {
            "reserved_role": DEVELOPMENT_ROLE,
            "cluster_count_per_family": 16,
            "internal_subroles_are_not_reusable_split_roles": True,
            "reference_fit": reference_fit,
            "candidate_selection": candidate_selection,
            "check": check,
            "cross_subrole_pooling": (
                "forbidden_except_declared_fixed_parameter_application"
            ),
            "check_feedback_into_fit_or_selection": "forbidden",
            "later_role_reuse": "forbidden",
        },
        "workload_contract": {
            "recognition_family_ids": list(RECOGNITION_FAMILIES),
            "out_of_library_family_id": OUT_OF_LIBRARY_FAMILY,
            "frame_transform_ids": list(FRAME_TRANSFORMS),
            "no_geometry_control_id": "seeded_distance_permutation",
            "nuisance_cells": cells,
            "nuisance_cell_count": len(cells),
            "case_count": 4224,
            "reference_fit_case_count": 1056,
            "candidate_selection_case_count": 1056,
            "check_case_count": 2112,
            "cases_are_generated_once_and_scored_against_all_candidates": True,
            "raw_or_per_case_persistence": "forbidden",
        },
        "provisional_parameter_contract": {
            "PS_v1_scale": {
                "support_subrole": REFERENCE_FIT_ROLE,
                "support_cases": "recognition_family_identity_frames_only",
                "estimator": (
                    "formal_calibration_scale_v1_least_squares_through_origin"
                ),
            },
            "LGD_v1_radius": {
                "support_subrole": REFERENCE_FIT_ROLE,
                "support_cases": "positive_identity_reference_distances_only",
                "estimator": "type_7_quantile_probability_0_25",
            },
            "OOD_reference": {
                "support_subrole": REFERENCE_FIT_ROLE,
                "support_cases": "all_declared_in_library_frames_and_controls",
                "feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
                "feature_normalization": "featurewise_median_and_positive_MAD",
                "nonconformity": (
                    "minimum_euclidean_distance_in_robust_normalized_feature_space"
                ),
                "zero_MAD": "fail_closed",
                "numeric_epsilon_or_floor": "forbidden",
                "post_support_feature_exclusion": "forbidden",
            },
            "OOD_cutoff": {
                "support_subrole": CANDIDATE_SELECTION_ROLE,
                "support_cases": "declared_in_library_cases_only",
                "alpha": OOD_ALPHA,
                "quantile_rule": "ceil_n_plus_1_times_one_minus_alpha_capped_at_n",
            },
            "portability": (
                "all_development_fits_are_discarded_after_this_gate_and_must_be_refit_on_fresh_metric_training_and_calibration_roles"
            ),
        },
        "candidate_selection_contract": {
            "support_subrole": CANDIDATE_SELECTION_ROLE,
            "candidate_id": "topology_tolerance_multiplier",
            "candidate_values": list(TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES),
            "objective_order": analysis_spec["development_candidate_contract"][
                "objective_order"
            ],
            "distance_margin_aggregate": (
                "minimum_across_PS_v1_PSE_v1_and_LGD_v1_stratum_minima"
            ),
            "edge_fidelity_aggregate": (
                "minimum_preserving_edge_f1_then_degree_rewire_detection_margin"
            ),
            "OOD_coverage_minimum": None,
            "OOD_coverage_interpretation": (
                "ranked_endpoint_without_predata_minimum_and_not_an_open_set_claim"
            ),
            "OOD_error_rate_maximum": OOD_ALPHA,
            "tie_break": "lowest_topology_tolerance_multiplier",
            "no_passing_candidate": (
                "stop_and_preserve_failure_without_check_access"
            ),
        },
        "fixed_candidate_check_contract": {
            "support_subrole": CHECK_ROLE,
            "refit": "forbidden",
            "required_gates": {
                "minimum_matched_PS_v1_margin": "strictly_greater_than_zero",
                "minimum_matched_PSE_v1_margin": "strictly_greater_than_zero",
                "minimum_matched_LGD_v1_margin": "strictly_greater_than_zero",
                "topology_class_accuracy_zero_missing": 1.0,
                "preserving_edge_fidelity_zero_missing": 1.0,
                "degree_rewire_edge_fidelity_zero_missing": (
                    "strictly_less_than_one"
                ),
                "partial_topology_abstention_rate": 1.0,
                "observer_OOD_error_rate": f"less_than_or_equal_to_{OOD_ALPHA}",
            },
            "observer_OOD_coverage": "report_without_predata_minimum",
            "failure_action": "preserve_failure_and_stop_before_metric_training",
        },
        "aggregate_output_contract": {
            "exact_file_set": sorted(
                {"stage2g_v3_development_summary.json", MANIFEST_FILENAME}
            ),
            "candidate_summary_rows": len(
                TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES
            ),
            "family_by_frame_by_cell_aggregates_required": True,
            "aggregate_counts_extrema_and_rates_only": True,
            "raw_observer_frames": "forbidden",
            "per_case_rows": "forbidden",
            "failure_package_uses_same_schema": True,
            "location": "outside_git",
        },
        "execution_authorization_gate": {
            "current_stage_authorizes_execution": False,
            "future_runner_requires_explicit_authorization_flag": True,
            "required_flag": AUTHORIZATION_FLAG,
            "authorized_input_role": DEVELOPMENT_ROLE,
            "all_other_reserved_roles": "forbidden",
            "model_inference": "forbidden",
            "next_step": (
                "explicit_user_authorization_for_stage2g_v3_development_execution"
            ),
        },
        "stop_conditions": [
            "any_upstream_digest_mismatch",
            "any_internal_subrole_case_or_seed_overlap",
            "any_check_feedback_into_fit_or_candidate_selection",
            "any_v1_or_v2_metric_value_or_parameter_feedback",
            "any_metric_training_calibration_primary_or_replication_support_access",
            "any_family_truth_or_audit_edge_used_as_observer_input",
            "any_raw_observer_frame_or_per_case_result_persistence",
            "any_nonpositive_frozen_feature_MAD",
            "any_numeric_epsilon_floor_or_post_support_feature_exclusion",
            "no_candidate_passes_the_frozen_selection_gate",
            "fixed_candidate_fails_any_development_check_gate",
        ],
        "limitations": [
            "plan-only artifact; no reserved support metric candidate or result was generated",
            "development-only fits and checks provide no calibration held-out replication model or scientific evidence",
            "future development execution requires separate explicit authorization and must preserve pass or failure without retry",
        ],
    }


def validate_stage2g_v3_development_plan(
    payload: dict[str, Any],
    *,
    successor_contract: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_stage2g_v3_development_plan(
            successor_contract=successor_contract,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_or_builder_error:{type(error).__name__}")
    if payload.get("schema_version") != PLAN_SCHEMA_VERSION:
        errors.append("invalid_stage2g_v3_development_plan_schema")
    if payload.get("evidence_class") != PLAN_EVIDENCE_CLASS:
        errors.append("invalid_stage2g_v3_development_plan_evidence_class")
    if payload.get("claim_classification") != PLAN_CLAIM_CLASSIFICATION:
        errors.append("invalid_stage2g_v3_development_plan_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if PROHIBITED_PLAN_FIELDS.intersection(_iter_field_names(payload)):
        errors.append("development_plan_contains_result_payload_or_selected_parameter")
    try:
        scope = payload["stage_scope"]
        if scope["plan_only"] is not True or any(
            scope.get(field) is not False
            for field in (
                "development_execution_authorized",
                "reserved_support_generation_authorized",
                "numeric_parameter_selection_authorized",
                "metric_training_authorized",
                "calibration_authorized",
                "primary_authorized",
                "replication_authorized",
                "model_inference_authorized",
            )
        ):
            errors.append("development_plan_execution_boundary_mismatch")
        population = payload["development_population"]
        if (
            population["reserved_role"] != DEVELOPMENT_ROLE
            or population["reference_fit"]["cluster_indices"] != list(range(0, 4))
            or population["candidate_selection"]["cluster_indices"]
            != list(range(4, 8))
            or population["check"]["cluster_indices"] != list(range(8, 16))
        ):
            errors.append("development_internal_subrole_partition_mismatch")
        seed_sets = [
            {
                seed
                for values in population[name]["seed_namespaces"].values()
                for seed in values
            }
            for name in ("reference_fit", "candidate_selection", "check")
        ]
        if any(
            left.intersection(right)
            for index, left in enumerate(seed_sets)
            for right in seed_sets[index + 1 :]
        ):
            errors.append("development_internal_subrole_seed_overlap")
        workload = payload["workload_contract"]
        if (
            workload["case_count"] != 4224
            or workload["reference_fit_case_count"] != 1056
            or workload["candidate_selection_case_count"] != 1056
            or workload["check_case_count"] != 2112
            or workload["nuisance_cell_count"] != 12
        ):
            errors.append("development_workload_count_mismatch")
        ood = payload["provisional_parameter_contract"]["OOD_reference"]
        if (
            ood["feature_ids"] != list(ELIGIBLE_OOD_FEATURE_IDS)
            or ood["zero_MAD"] != "fail_closed"
            or ood["numeric_epsilon_or_floor"] != "forbidden"
            or ood["post_support_feature_exclusion"] != "forbidden"
        ):
            errors.append("development_OOD_reference_contract_mismatch")
        gate = payload["execution_authorization_gate"]
        if (
            gate["current_stage_authorizes_execution"] is not False
            or gate["required_flag"] != AUTHORIZATION_FLAG
            or gate["authorized_input_role"] != DEVELOPMENT_ROLE
            or gate["all_other_reserved_roles"] != "forbidden"
        ):
            errors.append("development_authorization_gate_mismatch")
    except (KeyError, TypeError):
        errors.append("invalid_stage2g_v3_development_plan_shape")
    actual_sha256 = canonical_json_sha256(payload)
    expected_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and payload != expected:
        errors.append("development_plan_does_not_match_deterministic_builder")
    return {
        "schema_version": PLAN_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRE_EXECUTION_STAGE2G_V3_DEVELOPMENT_PLAN_VALIDATION",
        "claim_classification": PLAN_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "development_plan_id": payload.get("development_plan_id"),
        "expected_development_plan_sha256": expected_sha256,
        "actual_development_plan_sha256": actual_sha256,
        "development_plan_ready": not errors,
        "development_execution_authorized": False,
        "reserved_support_generated": False,
        "metric_values_read": False,
        "numeric_parameters_selected": False,
        "held_out_support_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_step": "guarded_runner_preflight_then_separate_execution_authorization",
    }


def build_plan_manifest(plan_path: Path, plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": PLAN_MANIFEST_SCHEMA_VERSION,
        "evidence_class": PLAN_EVIDENCE_CLASS,
        "claim_classification": PLAN_CLAIM_CLASSIFICATION,
        "development_plan_id": plan["development_plan_id"],
        "development_plan_canonical_sha256": canonical_json_sha256(plan),
        "exact_file_set": sorted(EXPECTED_PACKAGE_FILES),
        "files": [{"path": PLAN_FILENAME, "sha256": _sha256_file(plan_path)}],
        "development_execution_authorized": False,
        "reserved_support_generated": False,
        "scientific_claim_ready": False,
    }


def _validate_output_dir(*, output_dir: Path, repo_root: Path) -> Path:
    declared = output_dir.expanduser()
    if declared.is_symlink():
        raise ValueError("development plan output directory must not be a symlink")
    resolved = declared.resolve()
    assert_path_outside_repo(resolved, repo_root.resolve())
    if resolved.exists():
        if not resolved.is_dir() or any(resolved.iterdir()):
            raise ValueError("development plan output must be absent or empty")
    else:
        resolved.mkdir(parents=True)
    return resolved


def write_stage2g_v3_development_plan_package(
    *,
    successor_contract: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
) -> dict[str, str]:
    resolved = _validate_output_dir(output_dir=output_dir, repo_root=repo_root)
    plan = build_stage2g_v3_development_plan(
        successor_contract=successor_contract,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
    )
    validation = validate_stage2g_v3_development_plan(
        plan,
        successor_contract=successor_contract,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
    )
    if validation["valid"] is not True:
        raise ValueError("Stage 2G v3 development plan validation failed")
    plan_path = resolved / PLAN_FILENAME
    write_json_object(plan_path, plan)
    manifest_path = resolved / MANIFEST_FILENAME
    write_json_object(manifest_path, build_plan_manifest(plan_path, plan))
    return {
        "report_dir": str(resolved),
        "plan": str(plan_path),
        "manifest": str(manifest_path),
    }


def validate_stage2g_v3_development_plan_package(
    report_dir: Path,
    *,
    repo_root: Path,
    successor_contract: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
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
    actual_files = (
        {path.name for path in resolved.iterdir() if path.is_file()}
        if resolved.is_dir()
        else set()
    )
    actual_dirs = (
        [path for path in resolved.iterdir() if path.is_dir()]
        if resolved.is_dir()
        else []
    )
    if actual_files != EXPECTED_PACKAGE_FILES or actual_dirs:
        errors.append("package_file_set_mismatch")
    plan: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            plan = load_json_object(resolved / PLAN_FILENAME)
            manifest = load_json_object(resolved / MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"package_load_error:{type(error).__name__}")
    validation = (
        validate_stage2g_v3_development_plan(
            plan,
            successor_contract=successor_contract,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
        )
        if plan
        else {"valid": False, "errors": ["missing_development_plan"]}
    )
    if validation["valid"] is not True:
        errors.extend(f"plan:{error}" for error in validation["errors"])
    if manifest:
        expected_manifest = build_plan_manifest(resolved / PLAN_FILENAME, plan)
        if manifest.get("schema_version") != PLAN_MANIFEST_SCHEMA_VERSION:
            errors.append("invalid_plan_manifest_schema")
        if manifest != expected_manifest:
            errors.append("plan_manifest_mismatch")
    return {
        "schema_version": PLAN_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PRE_EXECUTION_STAGE2G_V3_DEVELOPMENT_PLAN_PACKAGE_CHECK",
        "claim_classification": PLAN_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "report_dir": str(resolved),
        "development_plan_id": plan.get("development_plan_id"),
        "development_plan_canonical_sha256": (
            canonical_json_sha256(plan) if plan else None
        ),
        "development_execution_authorized": False,
        "reserved_support_generated": False,
        "held_out_support_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _load_inputs(
    *,
    repo_root: Path,
    successor_path: Path,
    generator_path: Path,
    analysis_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return (
        load_json_object(_resolve(repo_root, successor_path)),
        load_json_object(_resolve(repo_root, generator_path)),
        load_json_object(_resolve(repo_root, analysis_path)),
    )


def _add_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--successor-contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--generator-spec", type=Path, default=V3_GENERATOR_SPEC_PATH)
    parser.add_argument("--analysis-spec", type=Path, default=V3_ANALYSIS_SPEC_PATH)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build the payload-free Stage 2G v3 development plan package."
    )
    _add_inputs(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        successor, generator, analysis = _load_inputs(
            repo_root=repo_root,
            successor_path=args.successor_contract,
            generator_path=args.generator_spec,
            analysis_path=args.analysis_spec,
        )
        paths = write_stage2g_v3_development_plan_package(
            successor_contract=successor,
            generator_spec=generator,
            analysis_spec=analysis,
            output_dir=args.output_dir,
            repo_root=repo_root,
        )
        validation = validate_stage2g_v3_development_plan_package(
            Path(paths["report_dir"]),
            repo_root=repo_root,
            successor_contract=successor,
            generator_spec=generator,
            analysis_spec=analysis,
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": PLAN_VALIDATION_SCHEMA_VERSION,
            "evidence_class": PLAN_EVIDENCE_CLASS,
            "claim_classification": PLAN_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"development_plan_input_error:{type(error).__name__}:{error}"],
            "development_execution_authorized": False,
            "reserved_support_generated": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "held_out_support_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the Stage 2G v3 development plan without execution."
    )
    _add_inputs(parser)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        successor, generator, analysis = _load_inputs(
            repo_root=repo_root,
            successor_path=args.successor_contract,
            generator_path=args.generator_spec,
            analysis_path=args.analysis_spec,
        )
        validation = (
            validate_stage2g_v3_development_plan_package(
                args.report_dir,
                repo_root=repo_root,
                successor_contract=successor,
                generator_spec=generator,
                analysis_spec=analysis,
            )
            if args.report_dir is not None
            else validate_stage2g_v3_development_plan(
                build_stage2g_v3_development_plan(
                    successor_contract=successor,
                    generator_spec=generator,
                    analysis_spec=analysis,
                ),
                successor_contract=successor,
                generator_spec=generator,
                analysis_spec=analysis,
            )
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": PLAN_VALIDATION_SCHEMA_VERSION,
            "evidence_class": PLAN_EVIDENCE_CLASS,
            "claim_classification": PLAN_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"development_plan_input_error:{type(error).__name__}:{error}"],
            "development_execution_authorized": False,
            "reserved_support_generated": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "held_out_support_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    validate_main()
