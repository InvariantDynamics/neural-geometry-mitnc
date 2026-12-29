from __future__ import annotations

import argparse
import hashlib
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, Sequence

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_analysis_spec import (
    V3_ANALYSIS_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_development_plan import (
    PLAN_FILENAME,
    build_stage2g_v3_development_plan,
    validate_stage2g_v3_development_plan_package,
)
from neural_geometry.known_geometry_stage2g_v3_development_runner import (
    MANIFEST_FILENAME,
    SUMMARY_FILENAME,
    validate_development_package,
)
from neural_geometry.known_geometry_stage2g_v3_generator import (
    V3_GENERATOR_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    CONTRACT_PATH,
)


REVIEW_SCHEMA_VERSION = "sno.known_geometry_stage2g_v3_failure_review.v1"
REVIEW_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_failure_review_validation.v1"
)
REVIEW_EVIDENCE_CLASS = "STAGE2G_V3_AGGREGATE_ONLY_DEVELOPMENT_FAILURE_REVIEW"
REVIEW_CLAIM_CLASSIFICATION = (
    "development_failure_review_not_calibration_heldout_model_or_scientific_evidence"
)
FAILURE_REVIEW_PATH = Path(
    "docs/reviews/stage2g-v3-development-failure-review-2026-08-04.md"
)
GENERATOR_SOURCE_PATH = Path(
    "src/neural_geometry/known_geometry_stage2g_v2_generator.py"
)

PRESERVING_FRAMES = (
    "identity",
    "coordinate_permutation",
    "seeded_gaussian_random_projection",
)
CONTROL_FRAMES = (
    "edge_rewiring",
    "degree_preserving_rewiring",
    "collapse_to_point",
    "seeded_distance_permutation",
)

OBSERVED_FAILURE: dict[str, Any] = {
    "source_commit": "810655e9cab8ff744b8d27a900a698b8c78100e3",
    "development_execution_id": (
        "known_geometry_stage2g_v3_development_execution_v1_c86e1749d7a24ff13523"
    ),
    "outcome_status": "FAIL_DEVELOPMENT_CHECK",
    "development_plan_id": (
        "known_geometry_stage2g_v3_development_execution_plan_v1_3626a9064e849a780edc"
    ),
    "development_plan_canonical_sha256": (
        "b23c0107bc60f3fc2a7bca54e68b4f5f5f9cab686a3b3756141b60f6a8177b19"
    ),
    "runner_configuration_canonical_sha256": (
        "84e0fda35db9055e8e6526674e41dec9948a5be3a77f43741794d0c1a440f517"
    ),
    "development_summary_canonical_sha256": (
        "457214b94508d4ec100a448727940f3913ec7f24188df3405d40e05888385afd"
    ),
    "summary_file_sha256": (
        "1f797f511193d71baf1203c4c3bf6fe426c2c5ed2fdf973b4494f152dd784c08"
    ),
    "manifest_file_sha256": (
        "aadb9774caa22abfc4f840b62c8ea0da584c34edfb17edb9cfe36e1ea18593ce"
    ),
    "reference_fit_support_digest": (
        "24fe3ceb33ce3d163f32c451bafde565de3ddd9df398701d3dde42d85fa6df9f"
    ),
    "candidate_selection_support_digest": (
        "35195c2086fc0f00e6c3627624c510f9ca28baa98d8a9f6245e7f824378a7363"
    ),
    "check_support_digest": (
        "ca5498a1df62a8f075f103217590668699e9f69aa9d399d7d6c3449325ade12d"
    ),
    "selected_topology_tolerance_multiplier": 0.02,
    "provisional_PS_v1_scale": 0.999326673515,
    "provisional_LGD_v1_radius": 0.664580774275,
    "selection_minimum_matched_LGD_v1_margin": 0.171150708544,
    "check_minimum_matched_LGD_v1_margin": -0.084105444818,
    "check_minimum_matched_PS_v1_margin": 0.022143172444,
    "check_minimum_matched_PSE_v1_margin": 0.022143172444,
    "check_observer_OOD_error_rate": 0.051587301587,
    "check_observer_OOD_coverage": 0.96875,
}

EXPECTED_ENVELOPE_ROWS = (
    {
        "family_id": "stochastic_line",
        "observation_noise_amplitude": 0.015,
        "minimum_control_LGD_v1": 0.854687331673,
        "maximum_preserving_LGD_v1": 0.809773103178,
        "aggregate_envelope_margin": 0.044914228495,
        "minimum_control_frame_id": "collapse_to_point",
        "maximum_preserving_frame_id": "seeded_gaussian_random_projection",
    },
    {
        "family_id": "stochastic_line",
        "observation_noise_amplitude": 0.03,
        "minimum_control_LGD_v1": 0.709374663443,
        "maximum_preserving_LGD_v1": 0.831076460298,
        "aggregate_envelope_margin": -0.121701796855,
        "minimum_control_frame_id": "collapse_to_point",
        "maximum_preserving_frame_id": "seeded_gaussian_random_projection",
    },
    {
        "family_id": "stochastic_tree",
        "observation_noise_amplitude": 0.03,
        "minimum_control_LGD_v1": 0.772243277635,
        "maximum_preserving_LGD_v1": 0.846012526395,
        "aggregate_envelope_margin": -0.07376924876,
        "minimum_control_frame_id": "collapse_to_point",
        "maximum_preserving_frame_id": "seeded_gaussian_random_projection",
    },
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binomial_upper_tail(*, trials: int, successes: int, probability: float) -> float:
    with localcontext() as context:
        context.prec = 50
        decimal_probability = Decimal(str(probability))
        complement = Decimal(1) - decimal_probability
        term = (
            Decimal(math.comb(trials, successes))
            * decimal_probability**successes
            * complement ** (trials - successes)
        )
        total = term
        for count in range(successes, trials):
            term *= (
                Decimal(trials - count)
                / Decimal(count + 1)
                * decimal_probability
                / complement
            )
            total += term
        return float(total)


def _wilson_interval(*, successes: int, trials: int, z: float = 1.95996398454) -> list[float]:
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / denominator
    spread = z * math.sqrt(
        rate * (1.0 - rate) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return [round(center - spread, 12), round(center + spread, 12)]


def _source_mechanism_bound(generator_source_text: str) -> bool:
    return all(
        token in generator_source_text
        for token in (
            'observed_coordinates = [[0.0] * SOURCE_DIMENSION',
            "_add_coordinate_noise(",
            '"PRESERVING_CANDIDATE" if preserving and not no_geometry_control else "CONTROL"',
        )
    )


def build_failure_review(
    *, failure_review_text: str, generator_source_text: str
) -> dict[str, Any]:
    ood_trials = 2016
    ood_errors = 104
    ood_limit = math.floor(ood_trials * 0.05)
    return {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "evidence_class": REVIEW_EVIDENCE_CLASS,
        "claim_classification": REVIEW_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "decision": "FAILURE_PRESERVED_SUCCESSOR_DESIGN_NOT_AUTHORIZED",
        "observed_failure": dict(OBSERVED_FAILURE),
        "operational_adjudication": {
            "v2_zero_MAD_defect_repaired": True,
            "v3_runner_completed_check_aggregation": True,
            "hardware_or_model_failure_supported": False,
            "result_is_valid_fail_closed_gate_failure": True,
        },
        "LGD_failure_adjudication": {
            "status": "CONFIRMED_HIGH_NOISE_CONTROL_INVERSION",
            "distance_gate_definition": (
                "minimum_control_minus_maximum_preserving_within_matched_family_cluster_noise_missing_strata"
            ),
            "aggregate_envelope_rows": [dict(row) for row in EXPECTED_ENVELOPE_ROWS],
            "recorded_check_margin": -0.084105444818,
            "recorded_minimum_localized_to": (
                "stochastic_line_at_noise_0.03_exact_cluster_and_missingness_not_recoverable"
            ),
            "dominant_control_frame": "collapse_to_point",
            "dominant_preserving_frame": "seeded_gaussian_random_projection",
            "source_mechanism": (
                "collapse_coordinates_are_zeroed_then_coordinate_noise_is_added_before_distances_are_computed"
            ),
            "source_mechanism_bound": _source_mechanism_bound(generator_source_text),
            "topology_tolerance_is_causal": False,
            "exact_cluster_recoverable": False,
        },
        "OOD_failure_adjudication": {
            "status": "SECONDARY_FINITE_SAMPLE_OVERRUN_NOT_CONFIRMED_STRUCTURAL_DEFECT",
            "recognition_case_count": ood_trials,
            "observed_error_count": ood_errors,
            "maximum_allowed_error_count": ood_limit,
            "excess_error_count": ood_errors - ood_limit,
            "observed_error_rate": round(ood_errors / ood_trials, 12),
            "one_sided_binomial_upper_tail_at_p_0_05": round(
                _binomial_upper_tail(
                    trials=ood_trials, successes=ood_errors, probability=0.05
                ),
                12,
            ),
            "wilson_95_interval": _wilson_interval(
                successes=ood_errors, trials=ood_trials
            ),
            "out_of_library_case_count": 96,
            "out_of_library_detected_count": 93,
            "out_of_library_missed_count": 3,
            "out_of_library_coverage": 0.96875,
            "preregistered_coverage_minimum_exists": False,
        },
        "ruled_out_or_not_supported": {
            "zero_MAD_operational_recurrence": True,
            "topology_candidate_selection_as_failure_source": True,
            "PS_v1_or_PSE_v1_ordering_failure": True,
            "hardware_failure": True,
            "model_inference_failure": True,
            "scientific_hypothesis_adjudication": True,
        },
        "limitations": {
            "raw_payloads_persisted": False,
            "per_case_rows_persisted": False,
            "aggregate_rows_persisted": True,
            "exact_failure_cluster_recoverable": False,
            "fresh_support_required_for_exact_cluster_resolution": True,
        },
        "failure_review_document_bound": all(
            token in failure_review_text
            for token in (
                OBSERVED_FAILURE["development_execution_id"],
                OBSERVED_FAILURE["development_summary_canonical_sha256"],
                "FAIL_DEVELOPMENT_CHECK",
                "-0.084105444818",
                "0.051587301587",
                "NO_RETRY",
            )
        ),
        "v3_retry_authorized": False,
        "v4_contract_authorized": False,
        "v4_execution_authorized": False,
        "metric_training_authorized": False,
        "calibration_authorized": False,
        "primary_authorized": False,
        "replication_authorized": False,
        "model_inference_authorized": False,
        "reserved_support_generated": False,
        "reserved_support_read": False,
        "next_step": "separate_payload_free_successor_contract_decision",
    }


def validate_failure_review(
    payload: dict[str, Any], *, failure_review_text: str, generator_source_text: str
) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema_version") != REVIEW_SCHEMA_VERSION:
        errors.append("invalid_failure_review_schema")
    if payload.get("evidence_class") != REVIEW_EVIDENCE_CLASS:
        errors.append("invalid_failure_review_evidence_class")
    if payload.get("claim_classification") != REVIEW_CLAIM_CLASSIFICATION:
        errors.append("invalid_failure_review_claim_classification")
    if payload.get("observed_failure") != OBSERVED_FAILURE:
        errors.append("observed_failure_binding_mismatch")
    expected = build_failure_review(
        failure_review_text=failure_review_text,
        generator_source_text=generator_source_text,
    )
    if payload != expected:
        errors.append("failure_review_payload_mismatch")
    if expected["failure_review_document_bound"] is not True:
        errors.append("failure_review_document_binding_missing")
    if expected["LGD_failure_adjudication"]["source_mechanism_bound"] is not True:
        errors.append("collapse_noise_source_mechanism_binding_missing")
    for field in (
        "scientific_claim_ready",
        "v3_retry_authorized",
        "v4_contract_authorized",
        "v4_execution_authorized",
        "metric_training_authorized",
        "calibration_authorized",
        "primary_authorized",
        "replication_authorized",
        "model_inference_authorized",
        "reserved_support_generated",
        "reserved_support_read",
    ):
        if payload.get(field) is not False:
            errors.append(f"failure_review_boundary_mismatch:{field}")
    return {
        "schema_version": REVIEW_VALIDATION_SCHEMA_VERSION,
        "evidence_class": REVIEW_EVIDENCE_CLASS,
        "claim_classification": REVIEW_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "review_canonical_sha256": canonical_json_sha256(payload),
        "LGD_root_cause_status": payload.get("LGD_failure_adjudication", {}).get(
            "status"
        ),
        "OOD_adjudication_status": payload.get("OOD_failure_adjudication", {}).get(
            "status"
        ),
        "v3_retry_authorized": False,
        "v4_contract_authorized": False,
        "v4_execution_authorized": False,
        "model_inference_authorized": False,
        "reserved_support_read": False,
        "scientific_claim_ready": False,
    }


def _aggregate_envelope_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for expected in EXPECTED_ENVELOPE_ROWS:
        matching = [
            row
            for row in rows
            if row.get("family_id") == expected["family_id"]
            and row.get("observation_noise_amplitude")
            == expected["observation_noise_amplitude"]
        ]
        controls = [row for row in matching if row.get("frame_id") in CONTROL_FRAMES]
        preserving = [
            row for row in matching if row.get("frame_id") in PRESERVING_FRAMES
        ]
        minimum_control = min(controls, key=lambda row: float(row["LGD_v1_min"]))
        maximum_preserving = max(
            preserving, key=lambda row: float(row["LGD_v1_max"])
        )
        result.append(
            {
                "family_id": expected["family_id"],
                "observation_noise_amplitude": expected[
                    "observation_noise_amplitude"
                ],
                "minimum_control_LGD_v1": float(minimum_control["LGD_v1_min"]),
                "maximum_preserving_LGD_v1": float(
                    maximum_preserving["LGD_v1_max"]
                ),
                "aggregate_envelope_margin": round(
                    float(minimum_control["LGD_v1_min"])
                    - float(maximum_preserving["LGD_v1_max"]),
                    12,
                ),
                "minimum_control_frame_id": minimum_control["frame_id"],
                "maximum_preserving_frame_id": maximum_preserving["frame_id"],
            }
        )
    return result


def _validate_exact_packages(
    *,
    repo_root: Path,
    plan_dir: Path,
    report_dir: Path,
    successor_contract: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    plan_validation = validate_stage2g_v3_development_plan_package(
        plan_dir,
        repo_root=repo_root,
        successor_contract=successor_contract,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
    )
    plan = load_json_object(plan_dir / PLAN_FILENAME)
    result_validation = validate_development_package(
        report_dir, repo_root=repo_root, plan=plan
    )
    summary = load_json_object(report_dir / SUMMARY_FILENAME)
    manifest = load_json_object(report_dir / MANIFEST_FILENAME)
    errors: list[str] = []
    if plan_validation.get("valid") is not True:
        errors.append("exact_plan_package_invalid")
    if result_validation.get("valid") is not True:
        errors.append("exact_execution_package_invalid")
    exact_fields = {
        "development_execution_id": OBSERVED_FAILURE["development_execution_id"],
        "outcome_status": "FAIL_DEVELOPMENT_CHECK",
        "reference_fit_support_digest": OBSERVED_FAILURE[
            "reference_fit_support_digest"
        ],
        "candidate_selection_support_digest": OBSERVED_FAILURE[
            "candidate_selection_support_digest"
        ],
        "check_support_digest": OBSERVED_FAILURE["check_support_digest"],
        "selected_topology_tolerance_multiplier": 0.02,
        "provisional_PS_v1_scale": 0.999326673515,
        "provisional_LGD_v1_radius": 0.664580774275,
    }
    for field, expected in exact_fields.items():
        if summary.get(field) != expected:
            errors.append(f"exact_execution_field_mismatch:{field}")
    if summary.get("check_gate", {}).get("minimum_matched_LGD_v1_margin") != -0.084105444818:
        errors.append("exact_check_LGD_margin_mismatch")
    if summary.get("check_gate", {}).get("observer_OOD_error_rate") != 0.051587301587:
        errors.append("exact_check_OOD_error_rate_mismatch")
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
    envelopes = _aggregate_envelope_rows(summary.get("family_frame_cell_summaries", []))
    if envelopes != [dict(row) for row in EXPECTED_ENVELOPE_ROWS]:
        errors.append("exact_aggregate_envelope_mismatch")
    if manifest.get("development_summary_canonical_sha256") != OBSERVED_FAILURE[
        "development_summary_canonical_sha256"
    ]:
        errors.append("exact_manifest_summary_digest_mismatch")
    return {
        "valid": not errors,
        "errors": sorted(set(errors)),
        "plan_package_valid": plan_validation.get("valid"),
        "execution_package_valid": result_validation.get("valid"),
        "aggregate_envelope_rows": envelopes,
        "reserved_support_recomputed": False,
        "raw_or_per_case_payloads_read": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the payload-free Stage 2G v3 development failure review "
            "without regenerating consumed support."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--successor-contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--redesign-spec", type=Path, default=STAGE2G_V2_REDESIGN_SPEC_PATH)
    parser.add_argument("--generator-spec", type=Path, default=V3_GENERATOR_SPEC_PATH)
    parser.add_argument("--analysis-spec", type=Path, default=V3_ANALYSIS_SPEC_PATH)
    parser.add_argument("--failure-review", type=Path, default=FAILURE_REVIEW_PATH)
    parser.add_argument("--plan-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        successor_contract = load_json_object(repo_root / args.successor_contract)
        generator_spec = load_json_object(repo_root / args.generator_spec)
        analysis_spec = load_json_object(repo_root / args.analysis_spec)
        failure_review_text = (repo_root / args.failure_review).read_text(
            encoding="utf-8"
        )
        generator_source_text = (repo_root / GENERATOR_SOURCE_PATH).read_text(
            encoding="utf-8"
        )
        plan = build_stage2g_v3_development_plan(
            successor_contract=successor_contract,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
        )
        if canonical_json_sha256(plan) != OBSERVED_FAILURE[
            "development_plan_canonical_sha256"
        ]:
            raise ValueError("frozen Stage 2G v3 plan binding mismatch")
        payload = build_failure_review(
            failure_review_text=failure_review_text,
            generator_source_text=generator_source_text,
        )
        validation = validate_failure_review(
            payload,
            failure_review_text=failure_review_text,
            generator_source_text=generator_source_text,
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
                successor_contract=successor_contract,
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
            "errors": [f"failure_review_error:{type(error).__name__}:{error}"],
            "v3_retry_authorized": False,
            "v4_contract_authorized": False,
            "v4_execution_authorized": False,
            "model_inference_authorized": False,
            "reserved_support_read": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
