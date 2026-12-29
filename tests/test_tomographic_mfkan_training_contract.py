from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.tomographic_mfkan_training_contract import (
    CONTRACT_SCHEMA_VERSION,
    build_training_contract,
    main,
    validate_main,
    validate_training_contract,
)
from neural_geometry.tomographic_surrogate_baseline import build_baseline_observer
from neural_geometry.tomographic_surrogate_dataset import build_surrogate_dataset


def sample_readout() -> dict[str, object]:
    rows = []
    panels = [
        ("weekdays_v0", "known_geometry_positive", "lexical_cycle", True, 0.7),
        ("weekdays_shuffled_labels_v0", "shuffled_control", "lexical_cycle", False, -0.1),
        ("months_offset_addition_multitemplate_v0", "operation_probe_positive", "operation_result_geometry", False, -0.05),
        ("months_offset_addition_multitemplate_answered_v0", "answer_visible_upper_bound", "answer_identity_geometry", True, 0.8),
        ("months_offset_addition_multitemplate_answered_shuffled_labels_v0", "shuffled_control", "answer_identity_geometry", False, 0.0),
    ]
    for model_index, model in enumerate(["pythia70m", "pythia160m", "pythia410m"]):
        for panel_index, (panel, role, family, passed, spearman) in enumerate(panels):
            rows.append(
                {
                    "frame_id": f"{model}__{panel}",
                    "model_key": model,
                    "prompt_set_id": panel,
                    "role": role,
                    "panel_family": family,
                    "run_id": f"run_{model}_{panel}",
                    "layer_indices": [model_index + panel_index],
                    "exploratory_gate_passed": passed,
                    "best_metric": {
                        "layer_index": model_index + panel_index,
                        "metric": "euclidean_distance",
                        "observed_spearman": spearman,
                        "permutation_percentile": 1.0 if passed else 0.1,
                        "passed_exploratory_gate": passed,
                    },
                    "prompt_payload_persisted": False,
                    "raw_payload_content_rendered": False,
                }
            )
    return {
        "schema_version": "sno.tomographic_scan_readout.v0",
        "scan_id": "pythia_family_baseline_tomographic_scan_v0",
        "planned_observer_frame_count": len(rows),
        "observed_frame_count": len(rows),
        "missing_frame_count": 0,
        "exploratory_gate_pass_count": sum(1 for row in rows if row["exploratory_gate_passed"] is True),
        "exploratory_gate_fail_count": sum(1 for row in rows if row["exploratory_gate_passed"] is False),
        "rows": rows,
        "missing_frames": [],
    }


def sample_zoom_targets() -> dict[str, object]:
    return {
        "schema_version": "sno.tomographic_zoom_targets.v0",
        "targets": [
            {"zoom_target_id": "stable_known_geometry_landmarks_v0", "priority": "high", "prompt_panels": ["weekdays_v0"]},
            {"zoom_target_id": "operation_probe_null_boundary_v0", "priority": "high", "prompt_panels": ["months_offset_addition_multitemplate_v0"]},
        ],
    }


def sample_dataset_and_baseline() -> tuple[dict[str, object], dict[str, object]]:
    dataset = build_surrogate_dataset(repo_root=Path.cwd(), readouts=[sample_readout()], zoom_targets=sample_zoom_targets())
    baseline = build_baseline_observer(dataset=dataset)
    return dataset, baseline


def test_mfkan_training_contract_declares_surrogate_observer_boundary() -> None:
    dataset, baseline = sample_dataset_and_baseline()
    contract = build_training_contract(dataset=dataset, baseline_report=baseline)
    serialized = json.dumps(contract, sort_keys=True).lower()

    assert contract["schema_version"] == CONTRACT_SCHEMA_VERSION
    assert contract["row_count"] == dataset["row_count"]
    assert contract["readiness"]["contract_ready_for_runner"] is True
    assert contract["readiness"]["runner_implemented"] is False
    assert contract["readiness"]["neural_claims_allowed"] is False
    assert "role_rate" in contract["mfkan_architecture_contract"]["minimum_required_baselines"]
    assert "normalized_layer_depth_basis" in contract["mfkan_architecture_contract"]["basis_groups"]
    assert "passed_exploratory_gate" == contract["targets"]["primary"]
    assert "validated sno" not in serialized
    assert validate_training_contract(contract)["valid"] is True


def test_mfkan_training_contract_rejects_missing_baseline_and_overclaim() -> None:
    dataset, baseline = sample_dataset_and_baseline()
    contract = build_training_contract(dataset=dataset, baseline_report=baseline)
    contract["baseline_summary"]["required_baselines_present"] = ["majority_pass_rate"]
    with pytest.raises(ValueError, match="missing required baselines"):
        validate_training_contract(contract)

    contract = build_training_contract(dataset=dataset, baseline_report=baseline)
    contract["limitations"].append("validated SNO production ready")
    with pytest.raises(ValueError, match="prohibited claim"):
        validate_training_contract(contract)


def test_mfkan_training_contract_cli_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    dataset, baseline = sample_dataset_and_baseline()
    dataset_path = tmp_path / "dataset.json"
    baseline_path = tmp_path / "baseline.json"
    output_path = tmp_path / "contract.json"
    dataset_path.write_text(json.dumps(dataset, indent=2, sort_keys=True) + "\n")
    baseline_path.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--baseline-report",
        str(baseline_path),
        "--output",
        str(output_path),
    ])
    validate_main(["--contract", str(output_path)])

    stdout = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in stdout
    assert payload["readiness"]["runner_implemented"] is False
