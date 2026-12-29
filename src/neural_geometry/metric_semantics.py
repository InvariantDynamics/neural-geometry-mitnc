from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.formal_metrics import FORMAL_METRIC_SCHEMA_VERSION
from neural_geometry.sno_metrics import CANONICAL_METRIC_IDS, CANONICAL_METRIC_SCHEMA_VERSION


METRIC_SEMANTICS_SCHEMA_VERSION = "sno.metric_semantics_crosswalk.v1"
METRIC_SEMANTICS_VALIDATION_SCHEMA_VERSION = "sno.metric_semantics_crosswalk_validation.v1"
METRIC_SEMANTICS_EVIDENCE_CLASS = "METRIC_SEMANTICS_CONTRACT"
METRIC_SEMANTICS_CLAIM_CLASSIFICATION = "metric_semantics_contract_not_sno_validity"
FORMAL_METRIC_SPEC_VERSION = FORMAL_METRIC_SCHEMA_VERSION


def build_metric_semantics_crosswalk() -> dict[str, Any]:
    return {
        "schema_version": METRIC_SEMANTICS_SCHEMA_VERSION,
        "formal_metric_spec_version": FORMAL_METRIC_SPEC_VERSION,
        "implementation_compatibility_version": CANONICAL_METRIC_SCHEMA_VERSION,
        "evidence_class": METRIC_SEMANTICS_EVIDENCE_CLASS,
        "claim_classification": METRIC_SEMANTICS_CLAIM_CLASSIFICATION,
        "crosswalk_status": "formal_v1_implemented_legacy_v0_frozen",
        "compatibility_policy": {
            "read_v0_artifacts": True,
            "rewrite_v0_values": False,
            "upgrade_v0_claims": False,
            "require_explicit_proxy_labels_in_new_reports": True,
        },
        "metrics": {
            "PSE": {
                "formal_object": "mean_relative_distance_error_under_a_declared_observer_frame",
                "v0_implementation": "evaluation_scale_fitted_mean_relative_distance_error",
                "alignment": "calibration_support_mismatch",
                "scientific_status": "synthetic_sanity_proxy_not_model_validity",
                "replacement_metric_id": "PSE_v1",
                "formal_metric_implemented": True,
                "claim_ready": False,
            },
            "PS": {
                "formal_object": "one_minus_declared_normalized_projection_shadow_error",
                "v0_implementation": "one_divided_by_one_plus_projection_shadow_error",
                "alignment": "transform_mismatch",
                "scientific_status": "legacy_bounded_preservation_proxy",
                "replacement_metric_id": "PS_v1",
                "formal_metric_implemented": True,
                "claim_ready": False,
            },
            "SO": {
                "formal_object": "metric_fidelity_times_coverage_times_stability_times_topology_preservation",
                "v0_implementation": "unweighted_mean_of_available_synthetic_components",
                "alignment": "aggregation_and_component_mismatch",
                "scientific_status": "legacy_synthetic_component_proxy",
                "replacement_metric_id": "SO_v1",
                "formal_metric_implemented": True,
                "claim_ready": False,
            },
            "LGD": {
                "formal_object": "global_mean_relative_geodesic_distortion_over_declared_local_pair_subset",
                "v0_implementation": "evaluation_scale_fitted_mean_relative_local_edge_error",
                "alignment": "calibration_and_radius_policy_mismatch",
                "scientific_status": "synthetic_sanity_proxy_not_model_validity",
                "replacement_metric_id": "LGD_v1",
                "formal_metric_implemented": True,
                "claim_ready": False,
            },
            "LGDisc": {
                "formal_object": "variance_or_dispersion_among_multiple_local_guidance_directions",
                "v0_implementation": "local_geodesic_distortion_divided_by_one_plus_local_geodesic_distortion",
                "alignment": "different_measured_object",
                "scientific_status": "legacy_mislabeled_bounded_lgd_proxy",
                "legacy_proxy_semantic_id": "LGD_bounded_proxy",
                "replacement_metric_id": "LGDisc_v1",
                "formal_metric_implemented": True,
                "claim_ready": False,
            },
        },
        "limitations": [
            "crosswalk and compatibility contract only; not validation of SNO on model activations",
            "v0 metric values remain readable but must not be upgraded into formal metric evidence",
            "formal v1 software semantics and deterministic reference tests do not establish scientific metric validity",
            "v0 values must never be numerically converted into or promoted as v1 values",
            "LGDisc v0 measures a bounded transform of LGD and does not measure guidance disagreement",
        ],
    }


def validate_metric_semantics_crosswalk(payload: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if canonical_json_sha256(payload) != canonical_json_sha256(build_metric_semantics_crosswalk()):
        errors.append("crosswalk_does_not_match_frozen_v1_contract")
    if payload.get("schema_version") != METRIC_SEMANTICS_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if payload.get("formal_metric_spec_version") != FORMAL_METRIC_SPEC_VERSION:
        errors.append("invalid_formal_metric_spec_version")
    if payload.get("implementation_compatibility_version") != CANONICAL_METRIC_SCHEMA_VERSION:
        errors.append("invalid_implementation_compatibility_version")
    if payload.get("evidence_class") != METRIC_SEMANTICS_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if payload.get("claim_classification") != METRIC_SEMANTICS_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    compatibility = payload.get("compatibility_policy")
    if not isinstance(compatibility, dict):
        errors.append("missing_compatibility_policy")
    else:
        expected_policy = {
            "read_v0_artifacts": True,
            "rewrite_v0_values": False,
            "upgrade_v0_claims": False,
            "require_explicit_proxy_labels_in_new_reports": True,
        }
        if compatibility != expected_policy:
            errors.append("invalid_compatibility_policy")
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
        errors.append("missing_metrics")
    if sorted(metrics) != sorted(CANONICAL_METRIC_IDS):
        errors.append("invalid_metric_id_coverage")
    for metric_id in CANONICAL_METRIC_IDS:
        metric = metrics.get(metric_id)
        if not isinstance(metric, dict):
            continue
        for field in ("formal_object", "v0_implementation", "alignment", "scientific_status"):
            if not isinstance(metric.get(field), str) or not metric[field]:
                errors.append(f"missing_{metric_id}_{field}")
        if metric.get("claim_ready") is not False:
            errors.append(f"{metric_id}_must_remain_claim_blocked")
        if metric.get("formal_metric_implemented") is not True:
            errors.append(f"{metric_id}_formal_v1_implementation_missing")
    lgdisc = metrics.get("LGDisc") if isinstance(metrics.get("LGDisc"), dict) else {}
    if lgdisc.get("alignment") != "different_measured_object":
        errors.append("lgdisc_mismatch_not_declared")
    if lgdisc.get("replacement_metric_id") != "LGDisc_v1":
        errors.append("formal_lgdisc_replacement_missing")
    if lgdisc.get("legacy_proxy_semantic_id") != "LGD_bounded_proxy":
        errors.append("lgdisc_legacy_proxy_label_missing")
    limitations = "\n".join(str(item) for item in payload.get("limitations", [])).lower()
    for required in (
        "do not establish scientific metric validity",
        "must never be numerically converted",
        "does not measure guidance disagreement",
    ):
        if required not in limitations:
            errors.append("missing_required_limitations")
            break
    return {
        "schema_version": METRIC_SEMANTICS_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "METRIC_SEMANTICS_CONTRACT_VALIDATION",
        "claim_classification": "metric_semantics_validation_not_sno_validity",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "metric_ids": sorted(metrics),
        "formal_metric_spec_version": payload.get("formal_metric_spec_version"),
        "implementation_compatibility_version": payload.get("implementation_compatibility_version"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the versioned SNO metric semantics crosswalk outside Git.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    assert_path_outside_repo(args.output, args.repo_root)
    payload = build_metric_semantics_crosswalk()
    write_json_object(args.output, payload)
    emit_validation_result(validate_metric_semantics_crosswalk(payload))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a versioned SNO metric semantics crosswalk.")
    parser.add_argument("--crosswalk", type=Path, required=True)
    args = parser.parse_args(argv)
    emit_validation_result(validate_metric_semantics_crosswalk(load_json_object(args.crosswalk)))


if __name__ == "__main__":
    main()
