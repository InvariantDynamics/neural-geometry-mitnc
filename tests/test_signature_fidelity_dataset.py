from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.signature_fidelity_dataset import (
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    build_signature_fidelity_dataset,
    main,
    validate_main,
    validate_signature_fidelity_dataset,
)
from neural_geometry.cyclic_tomology_open_registry import build_open_registry
from neural_geometry.cyclic_tomology_layer_profile import build_layer_profile
from neural_geometry.cyclic_tomology_pattern_catalog import build_pattern_catalog
from neural_geometry.cyclic_tomology_transition_matrix import build_transition_matrix


def sample_atlas() -> dict[str, object]:
    rows = []
    for layer, frame, full_r2, cycle, line in [
        (0, "cycle_distance", 0.20, 0.18, 0.01),
        (6, "line_distance", 0.35, 0.05, 0.25),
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


def sample_registry() -> dict[str, object]:
    layer_profile = build_layer_profile(sample_atlas())
    pattern_catalog = build_pattern_catalog(layer_profile)
    transition_matrix = build_transition_matrix(pattern_catalog)
    return build_open_registry(layer_profile, pattern_catalog, transition_matrix)


def test_signature_fidelity_dataset_is_metadata_only_contract() -> None:
    dataset = build_signature_fidelity_dataset(sample_registry(), source_registry_hash="a" * 64)
    serialized = json.dumps(dataset, sort_keys=True)
    row = dataset["rows"][0]

    assert dataset["schema_version"] == "sno.signature_fidelity_dataset.v0"
    assert dataset["claim_classification"] == SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION
    assert dataset["row_count"] == 1
    assert row["target"]["not_ground_truth"] is True
    assert row["uncertainty"]["abstain_from_authority"] is True
    assert row["leakage_group_id"]
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert validate_signature_fidelity_dataset(dataset)["valid"] is True


def test_signature_fidelity_validator_rejects_raw_payload_markers() -> None:
    dataset = build_signature_fidelity_dataset(sample_registry(), source_registry_hash="b" * 64)
    dataset["rows"][0]["prompt_text"] = "Monday follows Sunday"

    validation = validate_signature_fidelity_dataset(dataset)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "rows[0].prompt_text" in validation["prohibited_key_paths"]


def test_signature_fidelity_validator_rejects_authority_target() -> None:
    dataset = build_signature_fidelity_dataset(sample_registry(), source_registry_hash="c" * 64)
    dataset["rows"][0]["target"]["not_ground_truth"] = False

    validation = validate_signature_fidelity_dataset(dataset)

    assert validation["valid"] is False
    assert "row_target_must_be_not_ground_truth" in validation["errors"]


def test_signature_fidelity_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    registry_path = tmp_path / "open_tomology_registry.json"
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    registry_path.write_text(json.dumps(sample_registry(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--open-registry",
        str(registry_path),
        "--output",
        str(dataset_path),
    ])
    validate_main(["--dataset", str(dataset_path)])

    output = capsys.readouterr().out
    payload = json.loads(dataset_path.read_text())
    assert '"valid": true' in output
    assert payload["row_count"] == 1


def test_signature_fidelity_build_rejects_invalid_split_role() -> None:
    with pytest.raises(ValueError, match="unsupported split role"):
        build_signature_fidelity_dataset(sample_registry(), source_registry_hash="d" * 64, split_role="RANDOM_ROW_SPLIT")
