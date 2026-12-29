from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_tomology_layer_profile import build_layer_profile
from neural_geometry.cyclic_tomology_open_registry import build_open_registry
from neural_geometry.cyclic_tomology_pattern_catalog import build_pattern_catalog
from neural_geometry.cyclic_tomology_transition_matrix import build_transition_matrix
from neural_geometry.signature_fidelity_baseline_observer import build_baseline_observer_report
from neural_geometry.signature_fidelity_dataset import build_signature_fidelity_dataset
from neural_geometry.signature_fidelity_split_assignment import (
    SPLIT_ASSIGNMENT_CLAIM_CLASSIFICATION,
    assign_signature_fidelity_splits,
    main,
    validate_main,
    validate_split_assigned_dataset,
)


def sample_atlas() -> dict[str, Any]:
    rows = []
    specs = [
        ("pythia-test-a", "months_v0", 0, "cycle_distance", 0.70, 0.60, 0.05),
        ("pythia-test-a", "months_v0", 6, "cycle_distance", 0.85, 0.70, 0.02),
        ("pythia-test-b", "weekdays_v0", 0, "line_distance", 0.30, 0.05, 0.22),
        ("pythia-test-b", "weekdays_v0", 6, "line_distance", 0.38, 0.05, 0.28),
        ("pythia-test-c", "letters_v0", 0, "identity_distance", 0.15, 0.01, 0.02),
        ("pythia-test-c", "letters_v0", 6, "cycle_distance", 0.22, 0.12, 0.05),
    ]
    for model, prompt_set, layer, frame, full_r2, cycle, line in specs:
        rows.append(
            {
                "model_key": model,
                "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
                "prompt_set_id": prompt_set,
                "concept_family": f"{prompt_set}_family",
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
                "shared_collinear_explained_share": 0.04,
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
    return build_signature_fidelity_dataset(registry, source_registry_hash="f" * 64)


def test_split_assignment_is_grouped_and_metadata_only() -> None:
    assigned = assign_signature_fidelity_splits(sample_dataset(), seed="unit-test-seed")
    serialized = json.dumps(assigned, sort_keys=True)
    validation = validate_split_assigned_dataset(assigned)

    assert assigned["split_assignment"]["claim_classification"] == SPLIT_ASSIGNMENT_CLAIM_CLASSIFICATION
    assert assigned["split_assignment"]["random_row_splits_used"] is False
    assert "UNASSIGNED" not in {row["split_role"] for row in assigned["rows"]}
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert validation["valid"] is True


def test_split_assignment_is_deterministic() -> None:
    first = assign_signature_fidelity_splits(sample_dataset(), seed="same-seed")
    second = assign_signature_fidelity_splits(sample_dataset(), seed="same-seed")

    assert first["split_assignment"]["group_assignments"] == second["split_assignment"]["group_assignments"]
    assert [row["split_role"] for row in first["rows"]] == [row["split_role"] for row in second["rows"]]


def test_split_validator_rejects_group_split_across_roles() -> None:
    assigned = assign_signature_fidelity_splits(sample_dataset(), seed="unit-test-seed")
    assigned["rows"][0]["leakage_group_id"] = "shared"
    assigned["rows"][1]["leakage_group_id"] = "shared"
    assigned["rows"][0]["split_role"] = "METRIC_TRAINING"
    assigned["rows"][1]["split_role"] = "PRIMARY_EVALUATION"

    validation = validate_split_assigned_dataset(assigned)

    assert validation["valid"] is False
    assert "leakage_group_split_across_roles" in validation["errors"]


def test_split_assignment_enables_baseline_split_mode() -> None:
    assigned = assign_signature_fidelity_splits(
        sample_dataset(),
        seed="b",
        role_weights={"METRIC_TRAINING": 50, "CALIBRATION": 0, "PRIMARY_EVALUATION": 50, "REPLICATION": 0},
    )
    report = build_baseline_observer_report(assigned)

    assert report["scope"]["split_ready"] is True
    assert report["scope"]["mode"] == "declared_train_eval_split"
    assert report["scope"]["leakage_group_overlap"] == []


def test_split_assignment_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    assigned_path = tmp_path / "signature_fidelity_dataset_split.json"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output",
        str(assigned_path),
        "--seed",
        "cli-test-seed",
    ])
    validate_main(["--dataset", str(assigned_path)])

    output = capsys.readouterr().out
    payload = json.loads(assigned_path.read_text())
    assert '"valid": true' in output
    assert payload["split_assignment"]["seed"] == "cli-test-seed"
