from __future__ import annotations

import json
import copy
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.cyclic_tomology_layer_profile import build_layer_profile
from neural_geometry.cyclic_tomology_open_registry import build_open_registry
from neural_geometry.cyclic_tomology_pattern_catalog import build_pattern_catalog
from neural_geometry.cyclic_tomology_transition_matrix import build_transition_matrix
from neural_geometry.signature_fidelity_dataset import build_signature_fidelity_dataset
from neural_geometry.signature_fidelity_mfkan_surrogate import (
    MFKAN_SURROGATE_CLAIM_CLASSIFICATION,
    build_mfkan_surrogate_report,
    main,
    validate_main,
    validate_mfkan_surrogate_report,
)


def sample_atlas() -> dict[str, Any]:
    rows = []
    for layer, frame, full_r2, cycle, line in [
        (0, "cycle_distance", 0.20, 0.18, 0.01),
        (6, "line_distance", 0.35, 0.05, 0.25),
        (12, "cycle_distance", 0.70, 0.62, 0.02),
        (18, "line_distance", 0.74, 0.04, 0.66),
    ]:
        rows.append(
            {
                "model_key": "pythia-test",
                "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
                "prompt_set_id": "months_v0",
                "concept_family": "month_cyclic_order",
                "ground_truth_topology": "S1",
                "layer_index": layer,
                "metric": "cosine_distance",
                "dominant_frame": frame,
                "dominant_frame_r2": full_r2 - 0.01,
                "full_r2": full_r2,
                "cross_validated_r2": full_r2 - 0.05,
                "cycle_delta_r2_after_identity_and_line": 0.01,
                "cycle_share": cycle,
                "line_share": line,
                "identity_share": 0.02,
                "shared_collinear_explained_share": 0.03 + float(layer) / 100.0,
                "unexplained_residual_share": 1.0 - full_r2,
                "source_report": "decomposition.json",
            }
        )
    return {
        "schema_version": "sno.cyclic_structural_abstraction_tomography_atlas.v0",
        "claim_classification": "diagnostic_not_benchmark_claim",
        "rows": rows,
    }


def sample_dataset() -> dict[str, Any]:
    layer_profile = build_layer_profile(sample_atlas())
    pattern_catalog = build_pattern_catalog(layer_profile)
    transition_matrix = build_transition_matrix(pattern_catalog)
    registry = build_open_registry(layer_profile, pattern_catalog, transition_matrix)
    dataset = build_signature_fidelity_dataset(registry, source_registry_hash="f" * 64)
    if len(dataset["rows"]) == 1:
        duplicate = copy.deepcopy(dataset["rows"][0])
        duplicate["row_id"] = f"{duplicate['row_id']}-eval"
        duplicate["source_signature_id"] = f"{duplicate['source_signature_id']}-eval"
        dataset["rows"].append(duplicate)
        dataset["row_count"] = len(dataset["rows"])
    for index, row in enumerate(dataset["rows"]):
        row["split_role"] = "METRIC_TRAINING" if index % 2 == 0 else "PRIMARY_EVALUATION"
        row["leakage_group_id"] = f"group-{index}"
    return dataset


def test_mfkan_surrogate_report_is_metadata_only() -> None:
    report = build_mfkan_surrogate_report(sample_dataset())
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_mfkan_surrogate.v0"
    assert report["claim_classification"] == MFKAN_SURROGATE_CLAIM_CLASSIFICATION
    assert report["surrogate"]["surrogate_kind"] == "mfkan_inspired_additive_basis_ridge_classifier"
    assert report["surrogate"]["basis"]["lifted_dimension"] > 0
    assert report["evaluation"]["row_count"] > 0
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert validate_mfkan_surrogate_report(report)["valid"] is True


def test_mfkan_surrogate_can_include_point_field_descriptors() -> None:
    report = build_mfkan_surrogate_report(sample_dataset(), include_point_field=True, point_field_k=1)

    assert report["surrogate"]["surrogate_id"] == "mfkan_point_field_basis_ridge_v0"
    assert report["surrogate"]["point_field_features_enabled"] is True
    assert report["surrogate"]["point_field_k"] == 1
    assert "point_field_density_proxy" in report["surrogate"]["feature_names"]
    assert report["comparison"]["baseline_surrogate_id"] == "mfkan_metadata_basis_ridge_v0"
    assert report["comparison"]["candidate_surrogate_id"] == "mfkan_point_field_basis_ridge_v0"
    assert "accuracy_delta_vs_metadata_only" in report["comparison"]["delta"]
    assert report["negative_controls"][0]["control_id"] == "rotated_point_field_descriptors"
    assert validate_mfkan_surrogate_report(report)["valid"] is True


def test_mfkan_surrogate_validator_rejects_raw_payload_markers() -> None:
    report = build_mfkan_surrogate_report(sample_dataset())
    report["prompt_text"] = "raw prompt should not appear"

    validation = validate_mfkan_surrogate_report(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "prompt_text" in validation["prohibited_key_paths"]


def test_mfkan_surrogate_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    report_path = tmp_path / "mfkan_surrogate_report.json"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output",
        str(report_path),
        "--include-point-field",
        "--point-field-k",
        "1",
    ])
    validate_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["scope"]["mode"] == "declared_train_eval_split"
    assert payload["surrogate"]["point_field_features_enabled"] is True
