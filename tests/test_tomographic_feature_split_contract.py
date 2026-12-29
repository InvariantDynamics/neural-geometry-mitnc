from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.tomographic_feature_split_contract import (
    SPLIT_CONTRACT_SCHEMA_VERSION,
    build_feature_split_contract,
    main,
    validate_feature_split_contract,
    validate_main,
)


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


def test_feature_split_contract_holds_out_tinyllama_and_forbids_target_features() -> None:
    contract = build_feature_split_contract(dataset=feature_dataset())

    assert contract["schema_version"] == SPLIT_CONTRACT_SCHEMA_VERSION
    assert contract["split_summary"]["TEST_HELDOUT_MODEL"]["model_counts"] == {"tinyllama_1_1b_chat_v1": 1}
    assert contract["split_summary"]["DEV_HELDOUT_MODEL"]["model_counts"] == {"pythia12b": 1}
    assert contract["split_summary"]["TRAIN"]["model_counts"] == {"pythia410m": 1}
    assert contract["leakage_audit"]["leakage_group_overlap"] == []
    assert "observed_spearman" in contract["feature_policy"]["forbidden_input_features"]
    assert validate_feature_split_contract(contract)["valid"] is True


def test_feature_split_contract_validator_rejects_random_split_claim() -> None:
    contract = build_feature_split_contract(dataset=feature_dataset())
    contract["leakage_audit"]["random_row_splits_used"] = True

    validation = validate_feature_split_contract(contract)

    assert validation["valid"] is False
    assert "random_row_splits_must_not_be_used" in validation["errors"]


def test_feature_split_contract_cli_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    dataset_path = tmp_path / "dataset.json"
    output = tmp_path / "split_contract.json"
    dataset_path.write_text(json.dumps(feature_dataset(), indent=2) + "\n")

    main(["--repo-root", str(Path.cwd()), "--dataset", str(dataset_path), "--output", str(output)])
    validate_main(["--contract", str(output)])

    stdout = capsys.readouterr().out
    payload = json.loads(output.read_text())
    assert '"valid": true' in stdout
    assert payload["row_count"] == 3
