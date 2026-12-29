from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.benchmark_contracts import (
    validate_activation_manifest,
    validate_behavior_manifest,
    validate_metric_bundle_manifest,
)
from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_dataset import (
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ACTIVATION_DATASET_MANIFEST_SCHEMA_VERSION = "sno.signature_fidelity_activation_dataset_manifest.v0"
ACTIVATION_DATASET_MANIFEST_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_DATASET_MANIFEST_CONTRACT"
ACTIVATION_DATASET_MANIFEST_CLAIM_CLASSIFICATION = "activation_backed_signature_fidelity_manifest_not_benchmark_claim"
ACTIVATION_DATASET_MANIFEST_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_dataset_manifest_validation.v0"
ACTIVATION_DATASET_MANIFEST_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_DATASET_MANIFEST_VALIDATION"
ACTIVATION_DATASET_MANIFEST_VALIDATION_CLAIM_CLASSIFICATION = "activation_backed_signature_fidelity_manifest_validation_not_benchmark_claim"


def stable_manifest_id(*payloads: dict[str, Any]) -> str:
    encoded = json.dumps(payloads, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"signature_fidelity_activation_dataset_manifest_{hashlib.sha256(encoded).hexdigest()[:16]}"


def build_activation_dataset_manifest(
    *,
    activation_manifest: dict[str, Any],
    behavior_manifest: dict[str, Any],
    metric_bundle_manifest: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": ACTIVATION_DATASET_MANIFEST_SCHEMA_VERSION,
        "manifest_id": stable_manifest_id(activation_manifest, behavior_manifest, metric_bundle_manifest),
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_DATASET_MANIFEST_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_DATASET_MANIFEST_CLAIM_CLASSIFICATION,
        "source_manifests": {
            "activation_manifest_id": activation_manifest.get("manifest_id"),
            "behavior_manifest_id": behavior_manifest.get("manifest_id"),
            "metric_bundle_manifest_id": metric_bundle_manifest.get("manifest_id"),
            "benchmark_id": metric_bundle_manifest.get("benchmark_id"),
            "run_manifest_id": metric_bundle_manifest.get("run_manifest_id"),
            "split_manifest_id": metric_bundle_manifest.get("split_manifest_id"),
            "split_role": metric_bundle_manifest.get("split_role"),
            "model_ref": metric_bundle_manifest.get("model_ref"),
            "frame_policy": metric_bundle_manifest.get("frame_policy"),
        },
        "feature_extraction_boundary": {
            "status": "planned_metadata_contract_only",
            "payload_reading_allowed": False,
            "raw_payload_content_allowed": False,
            "allowed_current_inputs": [
                "validated activation artifact manifest metadata",
                "validated behavior artifact manifest metadata",
                "validated metric-bundle artifact manifest metadata",
                "manifest IDs, hashes, model refs, frame policy, split refs, and claim classes",
            ],
            "future_payload_access_requires": [
                "outside-Git lab root",
                "explicit extractor command",
                "metadata-only emitted dataset manifest",
                "raw-payload leak validation",
            ],
            "prohibited_outputs": [
                "prompt text",
                "raw logits",
                "raw hidden states",
                "tensor values",
                "top-token rows",
                "distance matrices",
                "metric arrays",
                "model outputs",
                "model weights",
            ],
        },
        "output_dataset_contract": {
            "schema_version": SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
            "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
            "dataset_family": "activation_backed_signature_fidelity_dataset",
            "default_split_role": "UNASSIGNED",
            "target_boundary": "diagnostic observer prediction labels only; not true latent geometry ground truth",
            "raw_payloads_in_dataset_allowed": False,
        },
        "decision_boundary": {
            "status": "contract_before_payload_extraction",
            "claim_boundary": "declares the activation-backed signature/fidelity dataset extraction boundary only; does not read payloads, build rows, validate SNO, prove topology recovery, or establish surrogate quality",
        },
        "limitations": [
            "metadata-only activation-backed signature/fidelity dataset manifest; not benchmark evidence",
            "does not read or validate raw artifact payload contents",
            "does not build an activation-backed dataset or train a surrogate observer",
            "does not validate SNO, topology recovery, DSSM behavior, H1, H2, steering, or production readiness",
        ],
    }


def _validate_source_manifests(source: dict[str, Any], activation_manifest: dict[str, Any], behavior_manifest: dict[str, Any], metric_bundle_manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for name, manifest, validator in [
        ("activation", activation_manifest, validate_activation_manifest),
        ("behavior", behavior_manifest, validate_behavior_manifest),
        ("metric_bundle", metric_bundle_manifest, validate_metric_bundle_manifest),
    ]:
        try:
            validator(manifest)
        except Exception as exc:  # noqa: BLE001 - validator reports contract errors as strings.
            errors.append(f"invalid_{name}_manifest:{exc.__class__.__name__}")
    if source.get("activation_manifest_id") != activation_manifest.get("manifest_id"):
        errors.append("activation_manifest_id_mismatch")
    if source.get("behavior_manifest_id") != behavior_manifest.get("manifest_id"):
        errors.append("behavior_manifest_id_mismatch")
    if source.get("metric_bundle_manifest_id") != metric_bundle_manifest.get("manifest_id"):
        errors.append("metric_bundle_manifest_id_mismatch")
    if metric_bundle_manifest.get("activation_manifest_id") != activation_manifest.get("manifest_id"):
        errors.append("metric_bundle_activation_ref_mismatch")
    if metric_bundle_manifest.get("behavior_manifest_id") != behavior_manifest.get("manifest_id"):
        errors.append("metric_bundle_behavior_ref_mismatch")
    for field in ["benchmark_id", "run_manifest_id", "split_manifest_id", "split_role"]:
        values = {activation_manifest.get(field), behavior_manifest.get(field), metric_bundle_manifest.get(field), source.get(field)}
        if len(values) != 1:
            errors.append(f"source_{field}_mismatch")
    if source.get("model_ref") != metric_bundle_manifest.get("model_ref"):
        errors.append("source_model_ref_mismatch")
    if source.get("frame_policy") != metric_bundle_manifest.get("frame_policy"):
        errors.append("source_frame_policy_mismatch")
    return errors


def validate_activation_dataset_manifest(
    manifest: dict[str, Any],
    *,
    activation_manifest: dict[str, Any] | None = None,
    behavior_manifest: dict[str, Any] | None = None,
    metric_bundle_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if manifest.get("schema_version") != ACTIVATION_DATASET_MANIFEST_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if manifest.get("evidence_class") != ACTIVATION_DATASET_MANIFEST_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if manifest.get("claim_classification") != ACTIVATION_DATASET_MANIFEST_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    source = manifest.get("source_manifests") if isinstance(manifest.get("source_manifests"), dict) else {}
    if not source:
        errors.append("missing_source_manifests")
    boundary = manifest.get("feature_extraction_boundary") if isinstance(manifest.get("feature_extraction_boundary"), dict) else {}
    if boundary.get("payload_reading_allowed") is not False:
        errors.append("payload_reading_must_be_false")
    if boundary.get("raw_payload_content_allowed") is not False:
        errors.append("raw_payload_content_must_be_false")
    output = manifest.get("output_dataset_contract") if isinstance(manifest.get("output_dataset_contract"), dict) else {}
    if output.get("schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_output_dataset_schema_version")
    if output.get("claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_output_dataset_claim_classification")
    if output.get("raw_payloads_in_dataset_allowed") is not False:
        errors.append("raw_payloads_in_dataset_must_be_false")
    if activation_manifest is not None and behavior_manifest is not None and metric_bundle_manifest is not None:
        errors.extend(_validate_source_manifests(source, activation_manifest, behavior_manifest, metric_bundle_manifest))
    prohibited_keys = walk_for_prohibited_keys(manifest)
    combined = json.dumps(manifest, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_DATASET_MANIFEST_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_DATASET_MANIFEST_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_DATASET_MANIFEST_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "manifest_id": manifest.get("manifest_id"),
        "benchmark_id": source.get("benchmark_id"),
        "run_manifest_id": source.get("run_manifest_id"),
        "split_manifest_id": source.get("split_manifest_id"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only extraction-boundary manifest shape and source-manifest consistency only",
            "does not read payloads, build datasets, validate SNO, or establish surrogate quality",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only activation-backed signature/fidelity dataset manifest.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--activation-manifest", required=True, type=Path)
    parser.add_argument("--behavior-manifest", required=True, type=Path)
    parser.add_argument("--metric-bundle-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    activation_manifest = load_json(Path(args.activation_manifest).resolve())
    behavior_manifest = load_json(Path(args.behavior_manifest).resolve())
    metric_bundle_manifest = load_json(Path(args.metric_bundle_manifest).resolve())
    manifest = build_activation_dataset_manifest(
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=metric_bundle_manifest,
    )
    write_json(output, manifest)
    validation = validate_activation_dataset_manifest(
        manifest,
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=metric_bundle_manifest,
    )
    print(json.dumps({"manifest": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only activation-backed signature/fidelity dataset manifest.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--activation-manifest", type=Path)
    parser.add_argument("--behavior-manifest", type=Path)
    parser.add_argument("--metric-bundle-manifest", type=Path)
    args = parser.parse_args(argv)
    activation_manifest = load_json(Path(args.activation_manifest).resolve()) if args.activation_manifest else None
    behavior_manifest = load_json(Path(args.behavior_manifest).resolve()) if args.behavior_manifest else None
    metric_bundle_manifest = load_json(Path(args.metric_bundle_manifest).resolve()) if args.metric_bundle_manifest else None
    validation = validate_activation_dataset_manifest(
        load_json(Path(args.manifest).resolve()),
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=metric_bundle_manifest,
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
