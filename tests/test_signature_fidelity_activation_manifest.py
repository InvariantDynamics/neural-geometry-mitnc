from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from neural_geometry.cyclic_benchmark_gates import load_json
from neural_geometry.signature_fidelity_activation_manifest import (
    ACTIVATION_DATASET_MANIFEST_CLAIM_CLASSIFICATION,
    build_activation_dataset_manifest,
    main,
    validate_activation_dataset_manifest,
    validate_main,
)


CONTRACT_ROOT = Path("protocols/benchmark_contracts")


def source_manifests() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    return (
        load_json(CONTRACT_ROOT / "cyclic_weekday_month_activation_manifest_v0.json"),
        load_json(CONTRACT_ROOT / "cyclic_weekday_month_behavior_manifest_v0.json"),
        load_json(CONTRACT_ROOT / "cyclic_weekday_month_metric_bundle_manifest_v0.json"),
    )


def test_activation_dataset_manifest_declares_metadata_only_boundary() -> None:
    activation_manifest, behavior_manifest, metric_bundle_manifest = source_manifests()
    manifest = build_activation_dataset_manifest(
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=metric_bundle_manifest,
    )
    validation = validate_activation_dataset_manifest(
        manifest,
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=metric_bundle_manifest,
    )
    serialized = json.dumps(manifest, sort_keys=True)

    assert manifest["schema_version"] == "sno.signature_fidelity_activation_dataset_manifest.v0"
    assert manifest["claim_classification"] == ACTIVATION_DATASET_MANIFEST_CLAIM_CLASSIFICATION
    assert manifest["feature_extraction_boundary"]["payload_reading_allowed"] is False
    assert manifest["feature_extraction_boundary"]["raw_payload_content_allowed"] is False
    assert manifest["output_dataset_contract"]["raw_payloads_in_dataset_allowed"] is False
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized


def test_activation_dataset_manifest_validator_rejects_source_manifest_drift() -> None:
    activation_manifest, behavior_manifest, metric_bundle_manifest = source_manifests()
    manifest = build_activation_dataset_manifest(
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=metric_bundle_manifest,
    )
    drifted_metric = copy.deepcopy(metric_bundle_manifest)
    drifted_metric["activation_manifest_id"] = "wrong"

    validation = validate_activation_dataset_manifest(
        manifest,
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=drifted_metric,
    )

    assert validation["valid"] is False
    assert "metric_bundle_activation_ref_mismatch" in validation["errors"]


def test_activation_dataset_manifest_validator_rejects_raw_payload_markers() -> None:
    activation_manifest, behavior_manifest, metric_bundle_manifest = source_manifests()
    manifest = build_activation_dataset_manifest(
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=metric_bundle_manifest,
    )
    manifest["logits"] = [0.1, 0.2]

    validation = validate_activation_dataset_manifest(manifest)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "logits" in validation["prohibited_key_paths"]


def test_activation_dataset_manifest_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "activation_dataset_manifest.json"
    activation_path = CONTRACT_ROOT / "cyclic_weekday_month_activation_manifest_v0.json"
    behavior_path = CONTRACT_ROOT / "cyclic_weekday_month_behavior_manifest_v0.json"
    metric_path = CONTRACT_ROOT / "cyclic_weekday_month_metric_bundle_manifest_v0.json"

    main([
        "--repo-root",
        str(Path.cwd()),
        "--activation-manifest",
        str(activation_path),
        "--behavior-manifest",
        str(behavior_path),
        "--metric-bundle-manifest",
        str(metric_path),
        "--output",
        str(output),
    ])
    validate_main([
        "--manifest",
        str(output),
        "--activation-manifest",
        str(activation_path),
        "--behavior-manifest",
        str(behavior_path),
        "--metric-bundle-manifest",
        str(metric_path),
    ])

    payload = json.loads(output.read_text())
    captured = capsys.readouterr().out
    assert '"valid": true' in captured
    assert payload["decision_boundary"]["status"] == "contract_before_payload_extraction"
