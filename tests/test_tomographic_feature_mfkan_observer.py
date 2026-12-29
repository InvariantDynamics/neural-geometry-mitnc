from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.tomographic_feature_baseline_observer import build_feature_baseline_observer
from neural_geometry.tomographic_feature_mfkan_observer import (
    FEATURE_MFKAN_SCHEMA_VERSION,
    build_feature_mfkan_observer,
    main,
    validate_feature_mfkan_observer,
    validate_main,
)
from neural_geometry.tomographic_feature_split_contract import build_feature_split_contract


def feature_row(row_id: str, model_key: str, *, passed: bool = True) -> dict[str, object]:
    return {
        "row_id": row_id,
        "source_scan_id": "tinyllama_z1_tomographic_scan_v0" if "tinyllama" in model_key else "pythia_family_baseline_tomographic_scan_v0",
        "source_run_id": f"run-{row_id}",
        "resolution_level": "Z1_COARSE_MORPHOLOGY",
        "model_key": model_key,
        "model_family": "llama_causal_lm" if "tinyllama" in model_key else "gpt_neox",
        "model_scale_rank": None,
        "hidden_state_tensor_count": 23,
        "prompt_set_id": "weekdays_v0",
        "panel_family": "lexical_cycle",
        "role": "known_geometry_positive",
        "concept_family": "weekday_cyclic_order",
        "ground_truth_topology": "S1",
        "layer_index": 22,
        "normalized_layer_depth": 1.0,
        "metric": "cosine_distance",
        "observed_spearman": 0.7,
        "permutation_percentile": 1.0,
        "passed_exploratory_gate": passed,
        "structure_neighbor_distance_mean": 0.1,
        "non_neighbor_distance_mean": 0.5,
        "neighbor_non_neighbor_margin": 0.4,
        "neighbor_non_neighbor_ratio": 0.2,
        "distance_unit_count": 7,
        "pair_count": 21,
        "structure_neighbor_pair_count": 7,
        "non_neighbor_pair_count": 14,
        "activation_mean": 0.0,
        "activation_std": 1.0,
        "activation_min": -1.0,
        "activation_max": 1.0,
        "activation_l2_norm_mean": 10.0,
        "zoom_target_membership": [],
        "zoom_priority": "none",
        "control_panel_id": "weekdays_shuffled_labels_v0",
        "paired_control_passed": False,
        "positive_control_spearman_delta": 0.5,
        "raw_payload_content_rendered": False,
    }


def feature_dataset() -> dict[str, object]:
    rows = [
        feature_row("r1", "pythia410m"),
        feature_row("r2", "pythia12b", passed=False),
        feature_row("r3", "tinyllama_1_1b_chat_v1"),
    ]
    return {
        "schema_version": "sno.tomographic_feature_dataset.v0",
        "created_at": "2026-05-26T00:00:00Z",
        "evidence_class": "DIAGNOSTIC_TOMOGRAPHIC_FEATURE_DATASET",
        "claim_classification": "tomographic_feature_dataset_not_model_evidence",
        "registry_id": "small_causal_lms_v0",
        "source_scan_roots": ["/tmp/example"],
        "row_granularity": "model_prompt_layer_metric",
        "row_count": len(rows),
        "rows": rows,
        "feature_families": ["observer_metadata"],
        "targets": ["passed_exploratory_gate"],
        "leakage_notes": [],
        "limitations": ["fixture only"],
    }


def test_feature_mfkan_observer_trains_and_compares_to_baselines() -> None:
    dataset = feature_dataset()
    split = build_feature_split_contract(dataset=dataset)
    baseline = build_feature_baseline_observer(dataset=dataset, split_contract=split)

    report = build_feature_mfkan_observer(dataset=dataset, split_contract=split, baseline_report=baseline, hidden_units=4, epochs=4)

    assert report["schema_version"] == FEATURE_MFKAN_SCHEMA_VERSION
    assert report["runner"]["weights_rendered"] is False
    assert report["runner"]["raw_feature_vectors_rendered"] is False
    assert report["evaluations"]["test_heldout_model"]["row_count"] == 1
    assert "nearest_centroid_accuracy" in report["baseline_comparisons"]["test_heldout_model"]
    assert validate_feature_mfkan_observer(report)["valid"] is True


def test_feature_mfkan_observer_validator_rejects_weight_payload_flag() -> None:
    dataset = feature_dataset()
    split = build_feature_split_contract(dataset=dataset)
    baseline = build_feature_baseline_observer(dataset=dataset, split_contract=split)
    report = build_feature_mfkan_observer(dataset=dataset, split_contract=split, baseline_report=baseline, hidden_units=4, epochs=4)
    report["runner"]["weights_rendered"] = True

    validation = validate_feature_mfkan_observer(report)

    assert validation["valid"] is False
    assert "raw_or_weight_payload_rendered" in validation["errors"]


def test_feature_mfkan_observer_cli_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    dataset = feature_dataset()
    split = build_feature_split_contract(dataset=dataset)
    baseline = build_feature_baseline_observer(dataset=dataset, split_contract=split)
    dataset_path = tmp_path / "dataset.json"
    split_path = tmp_path / "split.json"
    baseline_path = tmp_path / "baseline.json"
    output = tmp_path / "mfkan.json"
    dataset_path.write_text(json.dumps(dataset, indent=2) + "\n")
    split_path.write_text(json.dumps(split, indent=2) + "\n")
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--split-contract",
        str(split_path),
        "--baseline-report",
        str(baseline_path),
        "--output",
        str(output),
        "--hidden-units",
        "4",
        "--epochs",
        "4",
    ])
    validate_main(["--report", str(output)])

    stdout = capsys.readouterr().out
    payload = json.loads(output.read_text())
    assert '"valid": true' in stdout
    assert payload["source_row_count"] == 3
