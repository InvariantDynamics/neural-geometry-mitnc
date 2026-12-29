from __future__ import annotations

import argparse
import hashlib
import json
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
from neural_geometry.known_geometry_stage2g_preregistration import (
    FORMAL_METRIC_PROTOCOL_PATH,
)
from neural_geometry.known_geometry_stage2g_v2_analysis_spec import (
    OOD_ALPHA,
    TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES,
)
from neural_geometry.known_geometry_stage2g_v2_development_runner import (
    PROHIBITED_SUMMARY_FIELDS,
    _aggregate_check_rows,
    _fit_provisional_distance_parameters,
    _gate_summary,
    _score_bundle as _score_v2_bundle,
    _support_digest,
    select_development_candidate,
)
from neural_geometry.known_geometry_stage2g_v2_generator import (
    FRAME_TRANSFORMS,
    OUT_OF_LIBRARY_FAMILY,
    RECOGNITION_FAMILIES,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
    STAGE2G_V2_REDESIGN_SPEC_ID,
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_analysis_spec import (
    V3_ANALYSIS_SPEC_CANONICAL_SHA256,
    V3_ANALYSIS_SPEC_PATH,
    fit_ood_reference,
    observer_feature_vector,
)
from neural_geometry.known_geometry_stage2g_v3_development_plan import (
    AUTHORIZATION_FLAG,
    CANDIDATE_SELECTION_ROLE,
    CHECK_ROLE,
    DEVELOPMENT_ROLE,
    PLAN_FILENAME,
    REFERENCE_FIT_ROLE,
    build_stage2g_v3_development_plan,
    validate_stage2g_v3_development_plan,
    validate_stage2g_v3_development_plan_package,
)
from neural_geometry.known_geometry_stage2g_v3_generator import (
    V3_GENERATOR_SPEC_CANONICAL_SHA256,
    V3_GENERATOR_SPEC_PATH,
    _build_reserved_bundle,
    observer_adapter_input,
)
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_PATH,
    ELIGIBLE_OOD_FEATURE_IDS,
)


PREFLIGHT_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_development_runner_preflight.v1"
)
SUMMARY_SCHEMA_VERSION = "sno.known_geometry_stage2g_v3_development_summary.v1"
SUMMARY_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_development_summary_validation.v1"
)
MANIFEST_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_development_summary_manifest.v1"
)
PACKAGE_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_development_package_validation.v1"
)
RUNNER_IMPLEMENTATION_ID = "known_geometry_stage2g_v3_development_runner_v1"
RUNNER_EVIDENCE_CLASS = "STAGE2G_V3_DEVELOPMENT_RUNNER_SOFTWARE_PREFLIGHT"
RUNNER_CLAIM_CLASSIFICATION = (
    "runner_preflight_not_development_calibration_heldout_model_or_scientific_evidence"
)
DEVELOPMENT_EVIDENCE_CLASS = "DEVELOPMENT_ONLY_STAGE2G_V3_SYNTHETIC_EVIDENCE"
DEVELOPMENT_CLAIM_CLASSIFICATION = (
    "development_sensitivity_result_not_calibration_heldout_model_or_scientific_evidence"
)
SUMMARY_FILENAME = "stage2g_v3_development_summary.json"
MANIFEST_FILENAME = "report_package_manifest.json"
EXPECTED_PACKAGE_FILES = {SUMMARY_FILENAME, MANIFEST_FILENAME}

OPERATIONAL_FAILURE_STAGES = (
    "runner_preflight",
    "reference_fit_support_generation",
    "candidate_selection_support_generation",
    "provisional_distance_parameter_fit",
    "candidate_scoring_and_ood_reference_fit",
    "candidate_selection",
    "selected_candidate_reference_rebuild",
    "check_support_generation",
    "check_scoring_and_aggregation",
    "unclassified_execution",
)

RUNNER_CONFIGURATION: dict[str, Any] = {
    "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
    "authorized_role": DEVELOPMENT_ROLE,
    "reference_fit_cluster_indices": list(range(0, 4)),
    "candidate_selection_cluster_indices": list(range(4, 8)),
    "check_cluster_indices": list(range(8, 16)),
    "topology_tolerance_multiplier_candidates": list(
        TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES
    ),
    "eligible_OOD_feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
    "OOD_zero_MAD_action": "fail_closed",
    "OOD_numeric_epsilon_or_floor": "forbidden",
    "OOD_post_support_feature_exclusion": "forbidden",
    "reference_fit_case_count": 1056,
    "candidate_selection_case_count": 1056,
    "check_case_count": 2112,
    "full_case_count": 4224,
    "check_aggregate_row_count": 264,
    "OOD_alpha": OOD_ALPHA,
    "numeric_round_digits": 12,
    "successor_contract_sha256": CONTRACT_CANONICAL_SHA256,
    "generator_spec_sha256": V3_GENERATOR_SPEC_CANONICAL_SHA256,
    "analysis_spec_sha256": V3_ANALYSIS_SPEC_CANONICAL_SHA256,
    "inherited_v2_redesign_sha256": STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
    "all_other_reserved_roles": "forbidden",
    "model_inference": "forbidden",
}


class Stage2GV3DevelopmentStageError(RuntimeError):
    """Sanitized stage marker for preserving a future one-shot failure."""

    def __init__(self, stage: str, cause: Exception) -> None:
        if stage not in OPERATIONAL_FAILURE_STAGES:
            raise ValueError(f"unknown Stage 2G v3 operational stage: {stage}")
        self.stage = stage
        self.failure_code = type(cause).__name__
        super().__init__(f"{stage}:{self.failure_code}")


def _stage_failure(stage: str, error: Exception) -> Stage2GV3DevelopmentStageError:
    if isinstance(error, Stage2GV3DevelopmentStageError):
        return error
    return Stage2GV3DevelopmentStageError(stage, error)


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


def build_runner_preflight(
    *,
    plan: dict[str, Any],
    plan_dir: Path | None,
    repo_root: Path,
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    plan_validation = validate_stage2g_v3_development_plan(
        plan,
        successor_contract=successor_contract,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
    )
    if plan_validation["valid"] is not True:
        errors.extend(f"plan:{error}" for error in plan_validation["errors"])
    package_validation: dict[str, Any] | None = None
    if plan_dir is not None:
        package_validation = validate_stage2g_v3_development_plan_package(
            plan_dir,
            repo_root=repo_root,
            successor_contract=successor_contract,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
        )
        if package_validation["valid"] is not True:
            errors.extend(
                f"plan_package:{error}" for error in package_validation["errors"]
            )
    formal_validation = validate_formal_metric_protocol(formal_metric_protocol)
    if formal_validation["valid"] is not True:
        errors.append("formal_metric_protocol_validation_failed")
    if redesign_spec.get("redesign_spec_id") != STAGE2G_V2_REDESIGN_SPEC_ID or (
        canonical_json_sha256(redesign_spec)
        != STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256
    ):
        errors.append("inherited_v2_redesign_binding_mismatch")
    try:
        workload = plan["workload_contract"]
        population = plan["development_population"]
        gate = plan["execution_authorization_gate"]
        ood = plan["provisional_parameter_contract"]["OOD_reference"]
        if (
            workload["case_count"] != RUNNER_CONFIGURATION["full_case_count"]
            or workload["reference_fit_case_count"]
            != RUNNER_CONFIGURATION["reference_fit_case_count"]
            or workload["candidate_selection_case_count"]
            != RUNNER_CONFIGURATION["candidate_selection_case_count"]
            or workload["check_case_count"]
            != RUNNER_CONFIGURATION["check_case_count"]
        ):
            errors.append("runner_workload_binding_mismatch")
        if (
            population["reference_fit"]["cluster_indices"]
            != RUNNER_CONFIGURATION["reference_fit_cluster_indices"]
            or population["candidate_selection"]["cluster_indices"]
            != RUNNER_CONFIGURATION["candidate_selection_cluster_indices"]
            or population["check"]["cluster_indices"]
            != RUNNER_CONFIGURATION["check_cluster_indices"]
        ):
            errors.append("runner_subrole_binding_mismatch")
        if (
            ood["feature_ids"] != list(ELIGIBLE_OOD_FEATURE_IDS)
            or ood["zero_MAD"] != "fail_closed"
            or ood["numeric_epsilon_or_floor"] != "forbidden"
            or ood["post_support_feature_exclusion"] != "forbidden"
        ):
            errors.append("runner_OOD_feature_binding_mismatch")
        if gate["required_flag"] != AUTHORIZATION_FLAG:
            errors.append("runner_authorization_flag_mismatch")
        if plan["aggregate_output_contract"]["exact_file_set"] != sorted(
            EXPECTED_PACKAGE_FILES
        ):
            errors.append("runner_output_file_set_binding_mismatch")
    except (KeyError, TypeError):
        errors.append("invalid_runner_plan_binding_shape")
    return {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "evidence_class": RUNNER_EVIDENCE_CLASS,
        "claim_classification": RUNNER_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "runner_configuration_canonical_sha256": canonical_json_sha256(
            RUNNER_CONFIGURATION
        ),
        "development_plan_id": plan.get("development_plan_id"),
        "development_plan_canonical_sha256": canonical_json_sha256(plan),
        "plan_source": (
            "outside_git_exact_package"
            if plan_dir is not None
            else "deterministic_in_memory_builder"
        ),
        "plan_package_valid": (
            package_validation["valid"] if package_validation is not None else None
        ),
        "eligible_OOD_feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
        "development_runner_ready": not errors,
        "development_execution_authorized": False,
        "execution_requires_explicit_authorization": True,
        "required_authorization_flag": AUTHORIZATION_FLAG,
        "reserved_bundle_builder_invoked": False,
        "reserved_support_generated": False,
        "metric_values_read": False,
        "numeric_parameters_selected": False,
        "check_support_read": False,
        "metric_training_payloads_read": False,
        "calibration_payloads_read": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_step": (
            "explicit_user_authorization_for_stage2g_v3_development_execution"
        ),
        "limitations": [
            "preflights the exact v3 plan runner and aggregate output contract without generating reserved support",
            "does not select a candidate read check or later-role support or load a model",
        ],
    }


def _generate_reserved_bundle(
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    *,
    cluster_index: int,
    family_id: str,
    frame_transform_id: str,
    noise_amplitude: float,
    missing_point_count: int,
    no_geometry_control: bool,
) -> dict[str, Any]:
    return _build_reserved_bundle(
        successor_contract,
        redesign_spec,
        split_role=DEVELOPMENT_ROLE,
        cluster_index=cluster_index,
        family_id=family_id,
        frame_transform_id=frame_transform_id,
        noise_amplitude=noise_amplitude,
        missing_point_count=missing_point_count,
        no_geometry_control=no_geometry_control,
    )


def _generate_subrole_bundles(
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    *,
    cluster_indices: Sequence[int],
) -> list[dict[str, Any]]:
    bundles: list[dict[str, Any]] = []
    for noise_amplitude in (0.0, 0.0075, 0.015, 0.03):
        for missing_point_count in (0, 2, 4):
            for cluster_index in cluster_indices:
                for family_id in RECOGNITION_FAMILIES:
                    for frame_transform_id in FRAME_TRANSFORMS:
                        bundles.append(
                            _generate_reserved_bundle(
                                successor_contract,
                                redesign_spec,
                                cluster_index=cluster_index,
                                family_id=family_id,
                                frame_transform_id=frame_transform_id,
                                noise_amplitude=noise_amplitude,
                                missing_point_count=missing_point_count,
                                no_geometry_control=False,
                            )
                        )
                    bundles.append(
                        _generate_reserved_bundle(
                            successor_contract,
                            redesign_spec,
                            cluster_index=cluster_index,
                            family_id=family_id,
                            frame_transform_id="identity",
                            noise_amplitude=noise_amplitude,
                            missing_point_count=missing_point_count,
                            no_geometry_control=True,
                        )
                    )
                bundles.append(
                    _generate_reserved_bundle(
                        successor_contract,
                        redesign_spec,
                        cluster_index=cluster_index,
                        family_id=OUT_OF_LIBRARY_FAMILY,
                        frame_transform_id="identity",
                        noise_amplitude=noise_amplitude,
                        missing_point_count=missing_point_count,
                        no_geometry_control=False,
                    )
                )
    return bundles


def _score_bundle(
    bundle: dict[str, Any],
    *,
    scale: float,
    radius: float,
    tolerance_multiplier: float,
) -> dict[str, Any]:
    record = _score_v2_bundle(
        bundle,
        scale=scale,
        radius=radius,
        tolerance_multiplier=tolerance_multiplier,
    )
    record["observer_features"] = observer_feature_vector(
        observer_adapter_input(bundle),
        topology_tolerance_multiplier=tolerance_multiplier,
    )
    return record


def _fit_ood_reference(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [record for record in records if record["family_id"] in RECOGNITION_FAMILIES]
    if not rows:
        raise ValueError("OOD reference requires in-library records")
    fit = fit_ood_reference([row["observer_features"] for row in rows])
    return {
        **fit,
        "support_digest": canonical_json_sha256(
            sorted(row["case_digest"] for row in rows)
        ),
        "support_count": len(rows),
    }


def _summary_id(summary: dict[str, Any]) -> str:
    payload = {
        key: value
        for key, value in summary.items()
        if key != "development_execution_id"
    }
    return "known_geometry_stage2g_v3_development_execution_v1_" + (
        canonical_json_sha256(payload)[:20]
    )


def execute_development(
    *,
    plan: dict[str, Any],
    repo_root: Path,
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    authorize_stage2g_v3_development_execution: bool,
) -> dict[str, Any]:
    if authorize_stage2g_v3_development_execution is not True:
        raise ValueError("Stage 2G v3 development requires explicit execution authorization")
    try:
        preflight = build_runner_preflight(
            plan=plan,
            plan_dir=None,
            repo_root=repo_root,
            successor_contract=successor_contract,
            redesign_spec=redesign_spec,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
            formal_metric_protocol=formal_metric_protocol,
        )
        if preflight["valid"] is not True:
            raise ValueError("Stage 2G v3 development runner preflight failed")
    except Exception as error:
        raise _stage_failure("runner_preflight", error) from error

    try:
        reference_bundles = _generate_subrole_bundles(
            successor_contract,
            redesign_spec,
            cluster_indices=RUNNER_CONFIGURATION["reference_fit_cluster_indices"],
        )
        if len(reference_bundles) != 1056:
            raise ValueError("Stage 2G v3 reference-fit workload mismatch")
    except Exception as error:
        raise _stage_failure("reference_fit_support_generation", error) from error
    try:
        candidate_bundles = _generate_subrole_bundles(
            successor_contract,
            redesign_spec,
            cluster_indices=RUNNER_CONFIGURATION[
                "candidate_selection_cluster_indices"
            ],
        )
        if len(candidate_bundles) != 1056:
            raise ValueError("Stage 2G v3 candidate-selection workload mismatch")
    except Exception as error:
        raise _stage_failure("candidate_selection_support_generation", error) from error
    try:
        scale, radius = _fit_provisional_distance_parameters(reference_bundles)
    except Exception as error:
        raise _stage_failure("provisional_distance_parameter_fit", error) from error
    try:
        candidate_summaries: list[dict[str, Any]] = []
        for candidate in TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES:
            reference_records = [
                _score_bundle(
                    bundle,
                    scale=scale,
                    radius=radius,
                    tolerance_multiplier=candidate,
                )
                for bundle in reference_bundles
            ]
            selection_records = [
                _score_bundle(
                    bundle,
                    scale=scale,
                    radius=radius,
                    tolerance_multiplier=candidate,
                )
                for bundle in candidate_bundles
            ]
            ood_reference = _fit_ood_reference(reference_records)
            gate = _gate_summary(
                selection_records, reference=ood_reference, cutoff=None
            )
            candidate_summaries.append(
                {
                    "topology_tolerance_multiplier": candidate,
                    **gate,
                    "OOD_reference_feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
                    "OOD_reference_support_count": ood_reference["support_count"],
                    "OOD_reference_support_digest": ood_reference["support_digest"],
                }
            )
    except Exception as error:
        raise _stage_failure(
            "candidate_scoring_and_ood_reference_fit", error
        ) from error
    try:
        selected = select_development_candidate(candidate_summaries)
    except Exception as error:
        raise _stage_failure("candidate_selection", error) from error
    base: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "development_execution_id": None,
        "evidence_class": DEVELOPMENT_EVIDENCE_CLASS,
        "claim_classification": DEVELOPMENT_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "development_plan_binding": {
            "development_plan_id": plan["development_plan_id"],
            "canonical_sha256": canonical_json_sha256(plan),
        },
        "runner_binding": {
            "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
            "runner_configuration_canonical_sha256": canonical_json_sha256(
                RUNNER_CONFIGURATION
            ),
        },
        "executed_input_role": DEVELOPMENT_ROLE,
        "development_execution_authorized": True,
        "required_authorization_flag": AUTHORIZATION_FLAG,
        "frozen_OOD_feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
        "provisional_PS_v1_scale": scale,
        "provisional_LGD_v1_radius": radius,
        "provisional_parameters_portable": False,
        "reference_fit_support_digest": _support_digest(reference_bundles),
        "candidate_selection_support_digest": _support_digest(candidate_bundles),
        "candidate_summaries": candidate_summaries,
        "selected_topology_tolerance_multiplier": selected,
        "check_support_digest": None,
        "check_gate": None,
        "family_frame_cell_summaries": [],
        "raw_payloads_persisted": False,
        "per_case_rows_persisted": False,
        "metric_training_payloads_read": False,
        "calibration_payloads_read": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "retry_under_same_contract_authorized": False,
        "next_step": "stop_and_preserve_failure",
    }
    if selected is None:
        base.update(
            {
                "outcome_status": "FAIL_NO_DEVELOPMENT_CANDIDATE",
                "executed_case_count": 2112,
                "check_support_read": False,
            }
        )
    else:
        try:
            selected_reference = [
                _score_bundle(
                    bundle,
                    scale=scale,
                    radius=radius,
                    tolerance_multiplier=selected,
                )
                for bundle in reference_bundles
            ]
            selected_selection = [
                _score_bundle(
                    bundle,
                    scale=scale,
                    radius=radius,
                    tolerance_multiplier=selected,
                )
                for bundle in candidate_bundles
            ]
            ood_reference = _fit_ood_reference(selected_reference)
            selection_gate = _gate_summary(
                selected_selection,
                reference=ood_reference,
                cutoff=None,
            )
        except Exception as error:
            raise _stage_failure(
                "selected_candidate_reference_rebuild", error
            ) from error
        try:
            check_bundles = _generate_subrole_bundles(
                successor_contract,
                redesign_spec,
                cluster_indices=RUNNER_CONFIGURATION["check_cluster_indices"],
            )
            if len(check_bundles) != 2112:
                raise ValueError("Stage 2G v3 development check workload mismatch")
        except Exception as error:
            raise _stage_failure("check_support_generation", error) from error
        try:
            check_records = [
                _score_bundle(
                    bundle,
                    scale=scale,
                    radius=radius,
                    tolerance_multiplier=selected,
                )
                for bundle in check_bundles
            ]
            check_gate = _gate_summary(
                check_records,
                reference=ood_reference,
                cutoff=float(selection_gate["observer_OOD_cutoff"]),
            )
            passed = check_gate["gate_passed"] is True
            base.update(
                {
                    "outcome_status": (
                        "PASS_DEVELOPMENT_GATE"
                        if passed
                        else "FAIL_DEVELOPMENT_CHECK"
                    ),
                    "executed_case_count": 4224,
                    "check_support_read": True,
                    "check_support_digest": _support_digest(check_bundles),
                    "check_gate": check_gate,
                    "family_frame_cell_summaries": _aggregate_check_rows(
                        check_records
                    ),
                    "next_step": (
                        "payload_free_v3_metric_training_and_calibration_preregistration"
                        if passed
                        else "stop_and_preserve_failure"
                    ),
                }
            )
        except Exception as error:
            raise _stage_failure("check_scoring_and_aggregation", error) from error
    base["development_execution_id"] = _summary_id(base)
    return base


def validate_development_summary(
    summary: dict[str, Any], *, plan: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    if summary.get("schema_version") != SUMMARY_SCHEMA_VERSION:
        errors.append("invalid_development_summary_schema")
    if summary.get("evidence_class") != DEVELOPMENT_EVIDENCE_CLASS:
        errors.append("invalid_development_summary_evidence_class")
    if summary.get("claim_classification") != DEVELOPMENT_CLAIM_CLASSIFICATION:
        errors.append("invalid_development_summary_claim_classification")
    if PROHIBITED_SUMMARY_FIELDS.intersection(_iter_field_names(summary)):
        errors.append("development_summary_contains_raw_or_per_case_fields")
    if summary.get("development_plan_binding") != {
        "development_plan_id": plan["development_plan_id"],
        "canonical_sha256": canonical_json_sha256(plan),
    }:
        errors.append("development_summary_plan_binding_mismatch")
    if summary.get("development_execution_id") != _summary_id(summary):
        errors.append("development_execution_id_mismatch")
    if summary.get("development_execution_authorized") is not True:
        errors.append("development_authorization_receipt_missing")
    if summary.get("required_authorization_flag") != AUTHORIZATION_FLAG:
        errors.append("development_authorization_flag_mismatch")
    if summary.get("frozen_OOD_feature_ids") != list(ELIGIBLE_OOD_FEATURE_IDS):
        errors.append("development_OOD_feature_contract_mismatch")
    if summary.get("provisional_parameters_portable") is not False:
        errors.append("development_parameters_must_not_be_portable")
    for field in (
        "raw_payloads_persisted",
        "per_case_rows_persisted",
        "metric_training_payloads_read",
        "calibration_payloads_read",
        "primary_payloads_read",
        "replication_payloads_read",
        "model_inference_used",
        "retry_under_same_contract_authorized",
        "scientific_claim_ready",
    ):
        if summary.get(field) is not False:
            errors.append(f"development_boundary_flag_mismatch:{field}")
    outcome = summary.get("outcome_status")
    candidates = summary.get("candidate_summaries")
    if outcome == "FAIL_OPERATIONAL":
        if candidates != []:
            errors.append("operational_failure_candidate_summary_mismatch")
    elif (
        not isinstance(candidates, list)
        or len(candidates) != len(TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES)
        or [row.get("topology_tolerance_multiplier") for row in candidates]
        != list(TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES)
        or any(
            row.get("OOD_reference_feature_ids")
            != list(ELIGIBLE_OOD_FEATURE_IDS)
            for row in candidates
        )
    ):
        errors.append("development_candidate_summary_grid_mismatch")
    selected = summary.get("selected_topology_tolerance_multiplier")
    check_rows = summary.get("family_frame_cell_summaries")
    if outcome == "FAIL_NO_DEVELOPMENT_CANDIDATE":
        if (
            selected is not None
            or summary.get("check_support_read") is not False
            or summary.get("check_support_digest") is not None
            or summary.get("check_gate") is not None
            or check_rows != []
            or summary.get("executed_case_count") != 2112
        ):
            errors.append("no_candidate_failure_shape_mismatch")
    elif outcome in {"PASS_DEVELOPMENT_GATE", "FAIL_DEVELOPMENT_CHECK"}:
        if (
            selected not in TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES
            or summary.get("check_support_read") is not True
            or not isinstance(summary.get("check_support_digest"), str)
            or not isinstance(summary.get("check_gate"), dict)
            or not isinstance(check_rows, list)
            or len(check_rows) != RUNNER_CONFIGURATION["check_aggregate_row_count"]
            or summary.get("executed_case_count") != 4224
        ):
            errors.append("development_check_summary_shape_mismatch")
        else:
            passed = summary["check_gate"].get("gate_passed") is True
            expected_outcome = (
                "PASS_DEVELOPMENT_GATE"
                if passed
                else "FAIL_DEVELOPMENT_CHECK"
            )
            if outcome != expected_outcome:
                errors.append("development_check_outcome_mismatch")
    elif outcome == "FAIL_OPERATIONAL":
        if not isinstance(summary.get("failure_code"), str):
            errors.append("operational_failure_code_missing")
        failure_stage = summary.get("failure_stage")
        if failure_stage is not None and failure_stage not in OPERATIONAL_FAILURE_STAGES:
            errors.append("operational_failure_stage_invalid")
    else:
        errors.append("invalid_development_outcome_status")
    return {
        "schema_version": SUMMARY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "STAGE2G_V3_DEVELOPMENT_SUMMARY_VALIDATION",
        "claim_classification": DEVELOPMENT_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "development_execution_id": summary.get("development_execution_id"),
        "development_summary_canonical_sha256": canonical_json_sha256(summary),
        "outcome_status": outcome,
        "reserved_support_recomputed": False,
        "metric_training_payloads_read": False,
        "calibration_payloads_read": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def build_package_manifest(summary_path: Path, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "evidence_class": DEVELOPMENT_EVIDENCE_CLASS,
        "claim_classification": DEVELOPMENT_CLAIM_CLASSIFICATION,
        "development_execution_id": summary["development_execution_id"],
        "development_summary_canonical_sha256": canonical_json_sha256(summary),
        "development_plan_binding": summary["development_plan_binding"],
        "exact_file_set": sorted(EXPECTED_PACKAGE_FILES),
        "files": [{"path": SUMMARY_FILENAME, "sha256": _sha256_file(summary_path)}],
        "outcome_status": summary["outcome_status"],
        "raw_payloads_persisted": False,
        "per_case_rows_persisted": False,
        "scientific_claim_ready": False,
    }


def _validate_output_dir(*, output_dir: Path, repo_root: Path) -> Path:
    declared = output_dir.expanduser()
    if declared.is_symlink():
        raise ValueError("development output directory must not be a symlink")
    resolved = declared.resolve()
    assert_path_outside_repo(resolved, repo_root.resolve())
    if resolved.exists():
        if not resolved.is_dir() or any(resolved.iterdir()):
            raise ValueError("development output must be absent or empty")
    else:
        resolved.mkdir(parents=True)
    return resolved


def _operational_failure_summary(
    *, plan: dict[str, Any], failure_code: str, failure_stage: str | None = None
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "development_execution_id": None,
        "evidence_class": DEVELOPMENT_EVIDENCE_CLASS,
        "claim_classification": DEVELOPMENT_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "development_plan_binding": {
            "development_plan_id": plan["development_plan_id"],
            "canonical_sha256": canonical_json_sha256(plan),
        },
        "runner_binding": {
            "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
            "runner_configuration_canonical_sha256": canonical_json_sha256(
                RUNNER_CONFIGURATION
            ),
        },
        "executed_input_role": DEVELOPMENT_ROLE,
        "development_execution_authorized": True,
        "required_authorization_flag": AUTHORIZATION_FLAG,
        "frozen_OOD_feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
        "provisional_PS_v1_scale": None,
        "provisional_LGD_v1_radius": None,
        "provisional_parameters_portable": False,
        "reference_fit_support_digest": None,
        "candidate_selection_support_digest": None,
        "candidate_summaries": [],
        "selected_topology_tolerance_multiplier": None,
        "check_support_digest": None,
        "check_gate": None,
        "family_frame_cell_summaries": [],
        "outcome_status": "FAIL_OPERATIONAL",
        "failure_code": failure_code,
        "executed_case_count": None,
        "check_support_read": False,
        "raw_payloads_persisted": False,
        "per_case_rows_persisted": False,
        "metric_training_payloads_read": False,
        "calibration_payloads_read": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "retry_under_same_contract_authorized": False,
        "next_step": "stop_and_preserve_failure",
    }
    if failure_stage is not None:
        summary["failure_stage"] = failure_stage
    summary["development_execution_id"] = _summary_id(summary)
    return summary


def write_development_package(
    *,
    plan: dict[str, Any],
    repo_root: Path,
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    output_dir: Path,
    authorize_stage2g_v3_development_execution: bool,
) -> dict[str, str]:
    if authorize_stage2g_v3_development_execution is not True:
        raise ValueError("Stage 2G v3 development requires explicit execution authorization")
    resolved = _validate_output_dir(output_dir=output_dir, repo_root=repo_root)
    try:
        summary = execute_development(
            plan=plan,
            repo_root=repo_root,
            successor_contract=successor_contract,
            redesign_spec=redesign_spec,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
            formal_metric_protocol=formal_metric_protocol,
            authorize_stage2g_v3_development_execution=True,
        )
    except Exception as error:  # noqa: BLE001 - preserve one-shot operational failure
        if isinstance(error, Stage2GV3DevelopmentStageError):
            failure_code = error.failure_code
            failure_stage = error.stage
        else:
            failure_code = type(error).__name__
            failure_stage = "unclassified_execution"
        summary = _operational_failure_summary(
            plan=plan,
            failure_code=failure_code,
            failure_stage=failure_stage,
        )
    validation = validate_development_summary(summary, plan=plan)
    if validation["valid"] is not True:
        raise ValueError("Stage 2G v3 development summary validation failed")
    summary_path = resolved / SUMMARY_FILENAME
    write_json_object(summary_path, summary)
    manifest_path = resolved / MANIFEST_FILENAME
    write_json_object(manifest_path, build_package_manifest(summary_path, summary))
    return {
        "report_dir": str(resolved),
        "summary": str(summary_path),
        "manifest": str(manifest_path),
    }


def validate_development_package(
    report_dir: Path,
    *,
    repo_root: Path,
    plan: dict[str, Any],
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
    summary: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            summary = load_json_object(resolved / SUMMARY_FILENAME)
            manifest = load_json_object(resolved / MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"package_load_error:{type(error).__name__}")
    validation = (
        validate_development_summary(summary, plan=plan)
        if summary
        else {"valid": False, "errors": ["missing_development_summary"]}
    )
    if validation["valid"] is not True:
        errors.extend(f"summary:{error}" for error in validation["errors"])
    if manifest:
        expected_manifest = build_package_manifest(
            resolved / SUMMARY_FILENAME, summary
        )
        if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            errors.append("invalid_package_manifest_schema")
        if manifest != expected_manifest:
            errors.append("package_manifest_mismatch")
    return {
        "schema_version": PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "STAGE2G_V3_DEVELOPMENT_PACKAGE_CHECK",
        "claim_classification": DEVELOPMENT_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "report_dir": str(resolved),
        "development_execution_id": summary.get("development_execution_id"),
        "development_summary_canonical_sha256": (
            canonical_json_sha256(summary) if summary else None
        ),
        "outcome_status": summary.get("outcome_status"),
        "reserved_support_recomputed": False,
        "metric_training_payloads_read": False,
        "calibration_payloads_read": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _load_inputs(
    *,
    repo_root: Path,
    plan_dir: Path | None,
    successor_path: Path,
    redesign_path: Path,
    generator_path: Path,
    analysis_path: Path,
    formal_path: Path,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    successor = load_json_object(_resolve(repo_root, successor_path))
    redesign = load_json_object(_resolve(repo_root, redesign_path))
    generator = load_json_object(_resolve(repo_root, generator_path))
    analysis = load_json_object(_resolve(repo_root, analysis_path))
    formal = load_json_object(_resolve(repo_root, formal_path))
    plan = (
        build_stage2g_v3_development_plan(
            successor_contract=successor,
            generator_spec=generator,
            analysis_spec=analysis,
        )
        if plan_dir is None
        else load_json_object(_resolve(repo_root, plan_dir) / PLAN_FILENAME)
    )
    return plan, successor, redesign, generator, analysis, formal


def _add_inputs(parser: argparse.ArgumentParser, *, plan_required: bool) -> None:
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--plan-dir", type=Path, required=plan_required)
    parser.add_argument("--successor-contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--redesign-spec", type=Path, default=STAGE2G_V2_REDESIGN_SPEC_PATH)
    parser.add_argument("--generator-spec", type=Path, default=V3_GENERATOR_SPEC_PATH)
    parser.add_argument("--analysis-spec", type=Path, default=V3_ANALYSIS_SPEC_PATH)
    parser.add_argument(
        "--formal-metric-protocol",
        type=Path,
        default=FORMAL_METRIC_PROTOCOL_PATH,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Execute the separately authorized Stage 2G v3 development role."
    )
    _add_inputs(parser, plan_required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        plan, successor, redesign, generator, analysis, formal = _load_inputs(
            repo_root=repo_root,
            plan_dir=args.plan_dir,
            successor_path=args.successor_contract,
            redesign_path=args.redesign_spec,
            generator_path=args.generator_spec,
            analysis_path=args.analysis_spec,
            formal_path=args.formal_metric_protocol,
        )
        paths = write_development_package(
            plan=plan,
            repo_root=repo_root,
            successor_contract=successor,
            redesign_spec=redesign,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
            output_dir=args.output_dir,
            authorize_stage2g_v3_development_execution=(
                args.authorize_stage2g_v3_development_execution
            ),
        )
        validation = validate_development_package(
            Path(paths["report_dir"]), repo_root=repo_root, plan=plan
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": PREFLIGHT_SCHEMA_VERSION,
            "valid": False,
            "errors": [f"development_execution_error:{type(error).__name__}:{error}"],
            "development_execution_authorized": False,
            "reserved_support_generated": False,
            "check_support_read": False,
            "metric_training_payloads_read": False,
            "calibration_payloads_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Preflight the Stage 2G v3 development runner without execution."
    )
    _add_inputs(parser, plan_required=False)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        plan, successor, redesign, generator, analysis, formal = _load_inputs(
            repo_root=repo_root,
            plan_dir=args.plan_dir,
            successor_path=args.successor_contract,
            redesign_path=args.redesign_spec,
            generator_path=args.generator_spec,
            analysis_path=args.analysis_spec,
            formal_path=args.formal_metric_protocol,
        )
        validation = (
            validate_development_package(
                args.report_dir,
                repo_root=repo_root,
                plan=plan,
            )
            if args.report_dir is not None
            else build_runner_preflight(
                plan=plan,
                plan_dir=(
                    _resolve(repo_root, args.plan_dir)
                    if args.plan_dir is not None
                    else None
                ),
                repo_root=repo_root,
                successor_contract=successor,
                redesign_spec=redesign,
                generator_spec=generator,
                analysis_spec=analysis,
                formal_metric_protocol=formal,
            )
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": PREFLIGHT_SCHEMA_VERSION,
            "evidence_class": RUNNER_EVIDENCE_CLASS,
            "claim_classification": RUNNER_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"development_runner_input_error:{type(error).__name__}:{error}"],
            "development_execution_authorized": False,
            "reserved_bundle_builder_invoked": False,
            "reserved_support_generated": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "check_support_read": False,
            "metric_training_payloads_read": False,
            "calibration_payloads_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    validate_main()
