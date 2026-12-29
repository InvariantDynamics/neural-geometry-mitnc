from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, cast

from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import utc_timestamp
from neural_geometry.sno_metrics import (
    MODEL_ADAPTER_CLAIM_BOUNDARY,
    build_canonical_sno_metrics,
    validate_canonical_sno_metrics,
)

SNO_METRIC_ADAPTER_SCHEMA_VERSION = "sno.metric_adapter_contract.v0"
SNO_METRIC_ADAPTER_VALIDATION_SCHEMA_VERSION = "sno.metric_adapter_contract_validation.v0"
SNO_METRIC_ADAPTER_EVIDENCE_CLASS = "MODEL_FACING_SNO_METRIC_ADAPTER_CONTRACT"
SNO_METRIC_ADAPTER_CLAIM_CLASSIFICATION = "model_facing_metric_adapter_contract_only_not_sno_validity"

REQUIRED_OBSERVER_FRAME_FIELDS = {
    "system",
    "state",
    "projection",
    "metric",
    "density_measure",
    "intervention_family",
}
REQUIRED_ARTIFACT_REF_FIELDS = {"artifact_uri", "sha256", "storage_class", "manifest_id"}
REQUIRED_DISTANCE_SUMMARY_FIELDS = {
    "projection_shadow_error",
    "scale_fit",
    "max_projection_relative_error",
    "distance_correlation",
    "local_geodesic_distortion",
}
ALLOWED_STORAGE_CLASSES = {"external_lab_reference", "metadata_only_fixture"}


def stable_adapter_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sno_metric_adapter_{hashlib.sha256(encoded).hexdigest()[:16]}"


def _require_number(value: Any, field: str) -> float:
    if not isinstance(value, int | float):
        raise ValueError(f"{field} must be numeric")
    numeric = float(value)
    if numeric < 0.0:
        raise ValueError(f"{field} must be non-negative")
    return numeric


def _synthetic_local_vectors(local_geodesic_distortion: float) -> tuple[list[float], list[float]]:
    return [1.0], [1.0 + local_geodesic_distortion]


def build_model_facing_metric_adapter(
    *,
    source: dict[str, Any],
    observer_frame: dict[str, Any],
    distance_summary: dict[str, Any],
    topology_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    projection_shadow_error = _require_number(distance_summary.get("projection_shadow_error"), "projection_shadow_error")
    scale_fit = _require_number(distance_summary.get("scale_fit"), "scale_fit")
    max_projection_relative_error = _require_number(
        distance_summary.get("max_projection_relative_error"), "max_projection_relative_error"
    )
    distance_correlation = _require_number(distance_summary.get("distance_correlation"), "distance_correlation")
    local_geodesic = _require_number(distance_summary.get("local_geodesic_distortion"), "local_geodesic_distortion")
    expected_distances, observed_distances = _synthetic_local_vectors(local_geodesic)
    topology_preserved = None if topology_summary is None else topology_summary.get("preserved") is True
    canonical_metrics = build_canonical_sno_metrics(
        projection_shadow_error=projection_shadow_error,
        scale_fit=scale_fit,
        max_projection_relative_error=max_projection_relative_error,
        expected_distances=expected_distances,
        observed_distances=observed_distances,
        distance_correlation=distance_correlation,
        topology_preserved=topology_preserved,
        evidence_class=SNO_METRIC_ADAPTER_EVIDENCE_CLASS,
        claim_boundary=MODEL_ADAPTER_CLAIM_BOUNDARY,
    )
    canonical_metrics["metrics"]["LGD"]["value"] = local_geodesic
    canonical_metrics["metrics"]["LGD"]["max_relative_error"] = local_geodesic
    canonical_metrics["metrics"]["LGDisc"]["value"] = local_geodesic / (1.0 + local_geodesic)
    payload = {
        "source": source,
        "observer_frame": observer_frame,
        "distance_summary": distance_summary,
        "topology_summary": topology_summary,
        "canonical_metrics": canonical_metrics,
    }
    return {
        "schema_version": SNO_METRIC_ADAPTER_SCHEMA_VERSION,
        "adapter_id": stable_adapter_id(payload),
        "created_at": utc_timestamp(),
        "evidence_class": SNO_METRIC_ADAPTER_EVIDENCE_CLASS,
        "claim_classification": SNO_METRIC_ADAPTER_CLAIM_CLASSIFICATION,
        "source": source,
        "observer_frame": observer_frame,
        "distance_summary": distance_summary,
        "topology_summary": topology_summary,
        "canonical_metrics": canonical_metrics,
        "payload_policy": {
            "raw_payloads_embedded": False,
            "distance_matrices_embedded": False,
            "activations_embedded": False,
            "logits_embedded": False,
            "artifact_refs_only": True,
        },
        "limitations": [
            "model-facing SNO metric adapter contract only; not SNO validity evidence",
            "accepts aggregate distance/topology summaries and artifact references, not raw activations or distance matrices",
            "does not validate topology recovery in open models, H1/H2, behavior alignment, steering, or production readiness",
        ],
    }


def validate_model_facing_metric_adapter(payload: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema_version") != SNO_METRIC_ADAPTER_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if payload.get("evidence_class") != SNO_METRIC_ADAPTER_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if payload.get("claim_classification") != SNO_METRIC_ADAPTER_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    raw_source = payload.get("source")
    source = cast(dict[str, Any], raw_source) if isinstance(raw_source, dict) else {}
    raw_artifact_ref = source.get("metric_bundle_artifact_ref")
    artifact_ref = cast(dict[str, Any], raw_artifact_ref) if isinstance(raw_artifact_ref, dict) else {}
    missing_artifact = REQUIRED_ARTIFACT_REF_FIELDS - set(artifact_ref)
    if missing_artifact:
        errors.append("missing_metric_bundle_artifact_ref_fields")
    if artifact_ref and artifact_ref.get("storage_class") not in ALLOWED_STORAGE_CLASSES:
        errors.append("invalid_metric_bundle_storage_class")
    raw_observer_frame = payload.get("observer_frame")
    observer_frame = cast(dict[str, Any], raw_observer_frame) if isinstance(raw_observer_frame, dict) else {}
    if REQUIRED_OBSERVER_FRAME_FIELDS - set(observer_frame):
        errors.append("missing_observer_frame_fields")
    raw_distance_summary = payload.get("distance_summary")
    distance_summary = cast(dict[str, Any], raw_distance_summary) if isinstance(raw_distance_summary, dict) else {}
    if REQUIRED_DISTANCE_SUMMARY_FIELDS - set(distance_summary):
        errors.append("missing_distance_summary_fields")
    raw_policy = payload.get("payload_policy")
    policy = cast(dict[str, Any], raw_policy) if isinstance(raw_policy, dict) else {}
    for field in ["raw_payloads_embedded", "distance_matrices_embedded", "activations_embedded", "logits_embedded"]:
        if policy.get(field) is not False:
            errors.append(f"{field}_must_be_false")
    if policy.get("artifact_refs_only") is not True:
        errors.append("artifact_refs_only_must_be_true")
    canonical = payload.get("canonical_metrics")
    if not isinstance(canonical, dict):
        errors.append("missing_canonical_metrics")
    else:
        try:
            validate_canonical_sno_metrics(canonical)
        except Exception as exc:  # noqa: BLE001 - convert validator failure to contract error.
            errors.append(f"invalid_canonical_metrics:{exc.__class__.__name__}")
        if canonical.get("evidence_class") != SNO_METRIC_ADAPTER_EVIDENCE_CLASS:
            errors.append("canonical_metrics_evidence_class_mismatch")
        if canonical.get("claim_boundary") != MODEL_ADAPTER_CLAIM_BOUNDARY:
            errors.append("canonical_metrics_claim_boundary_mismatch")
    prohibited_keys = walk_for_prohibited_keys(payload)
    combined = json.dumps(payload, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": SNO_METRIC_ADAPTER_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "adapter_id": payload.get("adapter_id"),
        "metric_namespace": canonical.get("metric_namespace") if isinstance(canonical, dict) else None,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only model-facing metric adapter contracts only",
            "does not read artifact payloads or establish SNO validity on model activations",
        ],
    }


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a model-facing Canonical SNO Metrics v0 adapter contract.")
    parser.add_argument("--adapter", required=True, type=Path)
    args = parser.parse_args(argv)
    validation = validate_model_facing_metric_adapter(load_json(args.adapter))
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
