from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.sno_metric_adapter import (
    SNO_METRIC_ADAPTER_EVIDENCE_CLASS,
    build_model_facing_metric_adapter,
    validate_model_facing_metric_adapter,
)


def source() -> dict[str, object]:
    return {
        "source_report_id": "fixture_metric_bundle_summary_v0",
        "source_schema_version": "sno.metric_bundle_summary_fixture.v0",
        "metric_bundle_artifact_ref": {
            "manifest_id": "metric_bundle_manifest_fixture_v0",
            "artifact_uri": "lab://neural-geometry-lab/artifacts/fixture/metric_bundle.json",
            "sha256": "a" * 64,
            "storage_class": "metadata_only_fixture",
        },
        "model_ref": {
            "model_key": "fixture-model",
            "model_id": "fixture/model",
            "model_revision": "fixture-revision",
        },
    }


def observer_frame() -> dict[str, str]:
    return {
        "system": "fixture_model",
        "state": "final_token_hidden_state_summary",
        "projection": "aggregate_distance_summary",
        "metric": "cosine_distance_summary",
        "density_measure": "cluster_unit_summary",
        "intervention_family": "none",
    }


def distance_summary() -> dict[str, object]:
    return {
        "projection_shadow_error": 0.2,
        "scale_fit": 1.0,
        "max_projection_relative_error": 0.4,
        "distance_correlation": 0.8,
        "local_geodesic_distortion": 0.25,
    }


def test_model_facing_adapter_validates_metadata_safe_contract() -> None:
    report = build_model_facing_metric_adapter(
        source=source(),
        observer_frame=observer_frame(),
        distance_summary=distance_summary(),
        topology_summary={"preserved": True, "adapter": "threshold_graph_signature_v0"},
    )

    validation = validate_model_facing_metric_adapter(report)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert report["canonical_metrics"]["evidence_class"] == SNO_METRIC_ADAPTER_EVIDENCE_CLASS
    assert report["canonical_metrics"]["claim_boundary"] == "model_facing_metric_adapter_contract_only_not_sno_validity"
    assert report["canonical_metrics"]["metrics"]["PSE"]["direction"] == "lower_is_better"


def test_model_facing_adapter_rejects_raw_payload_keys() -> None:
    report = build_model_facing_metric_adapter(
        source=source(), observer_frame=observer_frame(), distance_summary=distance_summary()
    )
    report["source"]["distance_matrix"] = [[0.0, 1.0], [1.0, 0.0]]

    validation = validate_model_facing_metric_adapter(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "source.distance_matrix" in validation["prohibited_key_paths"]


def test_model_facing_adapter_rejects_missing_observer_frame_fields() -> None:
    frame = observer_frame()
    del frame["density_measure"]
    report = build_model_facing_metric_adapter(source=source(), observer_frame=frame, distance_summary=distance_summary())

    validation = validate_model_facing_metric_adapter(report)

    assert validation["valid"] is False
    assert "missing_observer_frame_fields" in validation["errors"]


def test_model_facing_adapter_rejects_claim_boundary_upgrade() -> None:
    report = build_model_facing_metric_adapter(source=source(), observer_frame=observer_frame(), distance_summary=distance_summary())
    report = json.loads(json.dumps(report))
    report["canonical_metrics"]["claim_boundary"] = "validated_sno_on_model_activations"

    validation = validate_model_facing_metric_adapter(report)

    assert validation["valid"] is False
    assert "canonical_metrics_claim_boundary_mismatch" in validation["errors"]


def test_model_facing_adapter_rejects_stale_derived_metrics() -> None:
    report = build_model_facing_metric_adapter(source=source(), observer_frame=observer_frame(), distance_summary=distance_summary())
    report = json.loads(json.dumps(report))
    report["canonical_metrics"]["metrics"]["PS"]["value"] = 1.0

    validation = validate_model_facing_metric_adapter(report)

    assert validation["valid"] is False
    assert any(error.startswith("invalid_canonical_metrics") for error in validation["errors"])


def test_model_facing_adapter_fixture_validates() -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "sno_metric_adapter" / "valid_model_facing_adapter_v0.json"
    report = json.loads(fixture_path.read_text())

    validation = validate_model_facing_metric_adapter(report)

    assert validation["valid"] is True
