from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_stage2g_v2_analysis_spec import (
    TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES,
    V2_ANALYSIS_SPEC_PATH,
    observer_feature_vector,
)
from neural_geometry.known_geometry_stage2g_v2_development_plan import (
    PLAN_FILENAME,
    build_stage2g_v2_development_plan,
    validate_stage2g_v2_development_plan_package,
)
from neural_geometry.known_geometry_stage2g_v2_development_runner import (
    MANIFEST_FILENAME,
    SUMMARY_FILENAME,
    validate_development_package,
)
from neural_geometry.known_geometry_stage2g_v2_generator import (
    FRAME_TRANSFORMS,
    MISSING_POINT_COUNTS,
    OBSERVATION_NOISE_AMPLITUDES,
    RECOGNITION_FAMILIES,
    V2_GENERATOR_SPEC_PATH,
    generate_v2_sentinel_bundle,
    observer_adapter_input,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)


REVIEW_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v2_operational_failure_review.v1"
)
REVIEW_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v2_operational_failure_review_validation.v1"
)
REVIEW_EVIDENCE_CLASS = "STAGE2G_V2_PAYLOAD_FREE_OPERATIONAL_FAILURE_REVIEW"
REVIEW_CLAIM_CLASSIFICATION = (
    "operational_failure_review_not_development_calibration_heldout_model_or_scientific_evidence"
)
FAILURE_REVIEW_PATH = Path(
    "docs/reviews/stage2g-v2-development-operational-failure-review-2026-08-03.md"
)
ROUND_DIGITS = 12

OBSERVED_FAILURE = {
    "development_execution_id": (
        "known_geometry_stage2g_v2_development_execution_v1_d3dcb2ca29051b61d52e"
    ),
    "outcome_status": "FAIL_OPERATIONAL",
    "failure_code": "ValueError",
    "development_plan_id": (
        "known_geometry_stage2g_v2_development_execution_plan_v1_a41f4c0ab73c8e0e2947"
    ),
    "development_plan_canonical_sha256": (
        "5aabfd4d036ee245523acec35370d8629abec799777c5b3d4531835406e033e7"
    ),
    "runner_configuration_canonical_sha256": (
        "b0a68a37d8b126c9ec818ba7cab02b91ef5e392e311e92b8dcafd0288f5b18e6"
    ),
    "development_summary_canonical_sha256": (
        "8deba9d6cc9477c3fa4f631f7d0529be885e9c3702912450951c9b98101eb8f1"
    ),
    "summary_file_sha256": (
        "c5b6b88d0acaee94559813bf0cd918e0d3f7a45e78b237215b2efd044676c362"
    ),
    "manifest_file_sha256": (
        "573c9b87744bc6451a4c82eec6052f51ebf741011295ba0959fc6d46b2aa8467"
    ),
}

EXPECTED_ZERO_MAD_FEATURES = {
    0.0: (
        "distance_q50",
        "graph_edge_density",
        "graph_max_degree_fraction",
        "triangle_slack_q10",
    ),
    0.005: ("distance_q50", "triangle_slack_q10"),
    0.01: ("distance_q50", "triangle_slack_q10"),
    0.02: ("distance_q50", "triangle_slack_q10"),
    0.03: ("distance_q50", "triangle_slack_q10"),
    0.04: ("distance_q50", "triangle_slack_q10"),
}

SUCCESSOR_CONTRACT_REQUIREMENTS = (
    "quarantine_the_consumed_v2_development_role_and_preserve_its_exact_failure",
    "freeze_a_new_versioned_analysis_contract_before_any_fresh_support_access",
    "exclude_or_predeclare_semantics_for_structurally_zero_MAD_features",
    "require_positive_MAD_for_every_eligible_OOD_feature_on_the_full_nonreserved_grid",
    "record_sanitized_failure_stage_and_exception_class_without_raw_payloads",
    "exercise_the_full_nonreserved_reference_to_OOD_path_before_authorization",
    "reserve_fresh_disjoint_successor_seed_namespaces",
    "retain_no_retry_no_pooling_outside_git_and_aggregate_only_boundaries",
)


def _type7_quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile requires support")
    ordered = sorted(float(value) for value in values)
    if any(not math.isfinite(value) for value in ordered):
        raise ValueError("quantile support must be finite")
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _median(values: Sequence[float]) -> float:
    return _type7_quantile(values, 0.5)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_nonreserved_ood_diagnostic(
    redesign_spec: dict[str, Any],
) -> dict[str, Any]:
    bundles: list[dict[str, Any]] = []
    for noise_amplitude in OBSERVATION_NOISE_AMPLITUDES:
        for missing_point_count in MISSING_POINT_COUNTS:
            for family_id in RECOGNITION_FAMILIES:
                for frame_transform_id in FRAME_TRANSFORMS:
                    bundles.append(
                        generate_v2_sentinel_bundle(
                            redesign_spec,
                            family_id=family_id,
                            frame_transform_id=frame_transform_id,
                            noise_amplitude=noise_amplitude,
                            missing_point_count=missing_point_count,
                        )
                    )
                bundles.append(
                    generate_v2_sentinel_bundle(
                        redesign_spec,
                        family_id=family_id,
                        frame_transform_id="identity",
                        noise_amplitude=noise_amplitude,
                        missing_point_count=missing_point_count,
                        no_geometry_control=True,
                    )
                )

    candidate_rows: list[dict[str, Any]] = []
    for candidate in TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES:
        feature_rows = [
            observer_feature_vector(
                observer_adapter_input(bundle),
                topology_tolerance_multiplier=candidate,
            )
            for bundle in bundles
        ]
        feature_statistics: list[dict[str, Any]] = []
        for feature_id in sorted(feature_rows[0]):
            values = [float(row[feature_id]) for row in feature_rows]
            center = _median(values)
            mad = _median([abs(value - center) for value in values])
            feature_statistics.append(
                {
                    "feature_id": feature_id,
                    "median": round(center, ROUND_DIGITS),
                    "MAD": round(mad, ROUND_DIGITS),
                    "unique_value_count": len(set(values)),
                }
            )
        candidate_rows.append(
            {
                "topology_tolerance_multiplier": candidate,
                "feature_count": len(feature_statistics),
                "zero_MAD_feature_ids": [
                    row["feature_id"]
                    for row in feature_statistics
                    if row["MAD"] <= 0.0
                ],
                "feature_statistics": feature_statistics,
            }
        )

    return {
        "evidence_class": "NONRESERVED_SENTINEL_OOD_DEGENERACY_DIAGNOSTIC",
        "sentinel_seed_policy": "fixed_explicit_nonreserved_seeds_at_or_above_900000",
        "nuisance_cell_count": (
            len(OBSERVATION_NOISE_AMPLITUDES) * len(MISSING_POINT_COUNTS)
        ),
        "bundle_count_per_candidate": len(bundles),
        "candidate_count": len(TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES),
        "feature_evaluation_count": len(bundles)
        * len(TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES),
        "candidate_diagnostics": candidate_rows,
        "distance_q50_zero_MAD_for_every_candidate": all(
            "distance_q50" in row["zero_MAD_feature_ids"] for row in candidate_rows
        ),
        "triangle_slack_q10_zero_MAD_for_every_candidate": all(
            "triangle_slack_q10" in row["zero_MAD_feature_ids"]
            for row in candidate_rows
        ),
        "reserved_support_generated": False,
        "reserved_support_read": False,
        "raw_or_per_case_payloads_persisted": False,
        "model_inference_used": False,
    }


def build_operational_failure_review(
    *, redesign_spec: dict[str, Any], failure_review_text: str
) -> dict[str, Any]:
    diagnostic = build_nonreserved_ood_diagnostic(redesign_spec)
    return {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "evidence_class": REVIEW_EVIDENCE_CLASS,
        "claim_classification": REVIEW_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "decision": "SUCCESSOR_CONTRACT_REQUIRED_NO_EXECUTION_AUTHORIZED",
        "observed_failure": dict(OBSERVED_FAILURE),
        "historical_trace_boundary": {
            "failure_stage_recorded": False,
            "exception_message_recorded": False,
            "exact_observed_raise_site_recoverable": False,
        },
        "nonreserved_ood_diagnostic": diagnostic,
        "root_cause_adjudication": {
            "status": "CONFIRMED_UNAVOIDABLE_CURRENT_PATH_DEFECT_NOT_HISTORICAL_TRACE",
            "contract_requirement": (
                "featurewise_median_and_positive_MAD_with_fail_closed_zero_scale"
            ),
            "implementation_mechanism": (
                "self_normalized_and_structurally_degenerate_features_have_zero_MAD"
            ),
            "first_candidate_tolerance_multiplier": 0.0,
            "first_sorted_unavoidable_zero_MAD_feature": "distance_q50",
            "current_runner_can_complete_OOD_reference_fit": False,
            "hardware_failure_supported": False,
            "scientific_hypothesis_adjudicated": False,
        },
        "test_gap": {
            "individual_feature_finiteness_was_tested": True,
            "authorized_reserved_execution_was_tested": False,
            "full_nonreserved_population_OOD_reference_fit_was_tested": False,
            "operational_failure_preservation_used_mocked_exception": True,
        },
        "failure_review_document_bound": all(
            token in failure_review_text
            for token in (
                OBSERVED_FAILURE["development_execution_id"],
                OBSERVED_FAILURE["development_summary_canonical_sha256"],
                "FAIL_OPERATIONAL",
                "distance_q50",
                "triangle_slack_q10",
                "NO_RETRY",
            )
        ),
        "successor_contract_requirements": list(SUCCESSOR_CONTRACT_REQUIREMENTS),
        "v2_retry_authorized": False,
        "successor_execution_authorized": False,
        "reserved_support_generated": False,
        "reserved_support_read": False,
        "raw_or_per_case_payloads_persisted": False,
        "model_inference_used": False,
        "next_step": "payload_free_versioned_successor_contract",
    }


def validate_operational_failure_review(
    payload: dict[str, Any],
    *,
    redesign_spec: dict[str, Any],
    failure_review_text: str,
) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema_version") != REVIEW_SCHEMA_VERSION:
        errors.append("invalid_operational_failure_review_schema")
    if payload.get("evidence_class") != REVIEW_EVIDENCE_CLASS:
        errors.append("invalid_operational_failure_review_evidence_class")
    if payload.get("claim_classification") != REVIEW_CLAIM_CLASSIFICATION:
        errors.append("invalid_operational_failure_review_claim_classification")
    if payload.get("observed_failure") != OBSERVED_FAILURE:
        errors.append("operational_failure_binding_mismatch")
    expected_diagnostic = build_nonreserved_ood_diagnostic(redesign_spec)
    if payload.get("nonreserved_ood_diagnostic") != expected_diagnostic:
        errors.append("nonreserved_OOD_diagnostic_mismatch")
    for row in expected_diagnostic["candidate_diagnostics"]:
        candidate = float(row["topology_tolerance_multiplier"])
        if row["zero_MAD_feature_ids"] != list(
            EXPECTED_ZERO_MAD_FEATURES[candidate]
        ):
            errors.append(f"unexpected_zero_MAD_feature_set:{candidate}")
    if payload.get("root_cause_adjudication", {}).get(
        "current_runner_can_complete_OOD_reference_fit"
    ) is not False:
        errors.append("current_runner_OOD_failure_must_be_preserved")
    if payload.get("successor_contract_requirements") != list(
        SUCCESSOR_CONTRACT_REQUIREMENTS
    ):
        errors.append("successor_contract_requirements_mismatch")
    for field in (
        "scientific_claim_ready",
        "v2_retry_authorized",
        "successor_execution_authorized",
        "reserved_support_generated",
        "reserved_support_read",
        "raw_or_per_case_payloads_persisted",
        "model_inference_used",
    ):
        if payload.get(field) is not False:
            errors.append(f"operational_failure_boundary_mismatch:{field}")
    expected_review = build_operational_failure_review(
        redesign_spec=redesign_spec,
        failure_review_text=failure_review_text,
    )
    if payload != expected_review:
        errors.append("operational_failure_review_payload_mismatch")
    if payload.get("failure_review_document_bound") is not True or (
        expected_review["failure_review_document_bound"] is not True
    ):
        errors.append("operational_failure_review_document_binding_missing")
    return {
        "schema_version": REVIEW_VALIDATION_SCHEMA_VERSION,
        "evidence_class": REVIEW_EVIDENCE_CLASS,
        "claim_classification": REVIEW_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "review_canonical_sha256": canonical_json_sha256(payload),
        "root_cause_status": payload.get("root_cause_adjudication", {}).get("status"),
        "v2_retry_authorized": False,
        "successor_execution_authorized": False,
        "reserved_support_generated": False,
        "reserved_support_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def _validate_exact_packages(
    *,
    repo_root: Path,
    plan_dir: Path,
    report_dir: Path,
    redesign_spec: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    plan_validation = validate_stage2g_v2_development_plan_package(
        plan_dir,
        repo_root=repo_root,
        redesign_spec=redesign_spec,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
    )
    plan = load_json_object(plan_dir / PLAN_FILENAME)
    result_validation = validate_development_package(
        report_dir,
        repo_root=repo_root,
        plan=plan,
    )
    summary = load_json_object(report_dir / SUMMARY_FILENAME)
    manifest = load_json_object(report_dir / MANIFEST_FILENAME)
    errors: list[str] = []
    if plan_validation.get("valid") is not True:
        errors.append("exact_plan_package_invalid")
    if result_validation.get("valid") is not True:
        errors.append("exact_execution_package_invalid")
    if summary.get("development_execution_id") != OBSERVED_FAILURE[
        "development_execution_id"
    ]:
        errors.append("exact_execution_id_mismatch")
    if summary.get("outcome_status") != "FAIL_OPERATIONAL":
        errors.append("exact_execution_outcome_mismatch")
    if summary.get("failure_code") != "ValueError":
        errors.append("exact_execution_failure_code_mismatch")
    if canonical_json_sha256(summary) != OBSERVED_FAILURE[
        "development_summary_canonical_sha256"
    ]:
        errors.append("exact_execution_summary_digest_mismatch")
    if _sha256_file(report_dir / SUMMARY_FILENAME) != OBSERVED_FAILURE[
        "summary_file_sha256"
    ]:
        errors.append("exact_execution_summary_file_hash_mismatch")
    if _sha256_file(report_dir / MANIFEST_FILENAME) != OBSERVED_FAILURE[
        "manifest_file_sha256"
    ]:
        errors.append("exact_execution_manifest_file_hash_mismatch")
    return {
        "valid": not errors,
        "errors": sorted(set(errors)),
        "plan_package_valid": plan_validation.get("valid"),
        "execution_package_valid": result_validation.get("valid"),
        "manifest_summary_digest": manifest.get(
            "development_summary_canonical_sha256"
        ),
        "reserved_support_recomputed": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the payload-free Stage 2G v2 operational failure review "
            "without regenerating consumed support."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--redesign-spec", type=Path, default=STAGE2G_V2_REDESIGN_SPEC_PATH
    )
    parser.add_argument("--generator-spec", type=Path, default=V2_GENERATOR_SPEC_PATH)
    parser.add_argument("--analysis-spec", type=Path, default=V2_ANALYSIS_SPEC_PATH)
    parser.add_argument("--failure-review", type=Path, default=FAILURE_REVIEW_PATH)
    parser.add_argument("--plan-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        redesign_spec = load_json_object(repo_root / args.redesign_spec)
        generator_spec = load_json_object(repo_root / args.generator_spec)
        analysis_spec = load_json_object(repo_root / args.analysis_spec)
        failure_review_text = (repo_root / args.failure_review).read_text(
            encoding="utf-8"
        )
        plan = build_stage2g_v2_development_plan(
            redesign_spec=redesign_spec,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
        )
        if canonical_json_sha256(plan) != OBSERVED_FAILURE[
            "development_plan_canonical_sha256"
        ]:
            raise ValueError("frozen Stage 2G v2 plan binding mismatch")
        payload = build_operational_failure_review(
            redesign_spec=redesign_spec,
            failure_review_text=failure_review_text,
        )
        validation = validate_operational_failure_review(
            payload,
            redesign_spec=redesign_spec,
            failure_review_text=failure_review_text,
        )
        if (args.plan_dir is None) != (args.report_dir is None):
            validation["valid"] = False
            validation["errors"] = [
                *validation["errors"],
                "plan_dir_and_report_dir_must_be_supplied_together",
            ]
        elif args.plan_dir is not None and args.report_dir is not None:
            exact = _validate_exact_packages(
                repo_root=repo_root,
                plan_dir=args.plan_dir.resolve(),
                report_dir=args.report_dir.resolve(),
                redesign_spec=redesign_spec,
                generator_spec=generator_spec,
                analysis_spec=analysis_spec,
            )
            validation["exact_package_binding"] = exact
            if exact["valid"] is not True:
                validation["valid"] = False
                validation["errors"] = sorted(
                    set([*validation["errors"], *exact["errors"]])
                )
        else:
            validation["exact_package_binding"] = {
                "valid": None,
                "status": "not_read_default_payload_free_validation",
                "reserved_support_recomputed": False,
            }
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": REVIEW_VALIDATION_SCHEMA_VERSION,
            "evidence_class": REVIEW_EVIDENCE_CLASS,
            "claim_classification": REVIEW_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"operational_failure_review_error:{type(error).__name__}:{error}"],
            "v2_retry_authorized": False,
            "successor_execution_authorized": False,
            "reserved_support_generated": False,
            "reserved_support_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
