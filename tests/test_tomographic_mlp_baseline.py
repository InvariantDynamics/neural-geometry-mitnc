from __future__ import annotations

import copy
from pathlib import Path

import pytest

from neural_geometry.tomographic_mfkan_comparison import build_comparison
from neural_geometry.tomographic_mfkan_training_contract import build_training_contract
from neural_geometry.tomographic_mfkan_training_runner import build_training_run
from neural_geometry.tomographic_mlp_baseline import (
    MLP_BASELINE_RUNNER_ID,
    build_mlp_baseline_run,
    validate_mlp_baseline_run,
)
from neural_geometry.tomographic_surrogate_baseline import build_baseline_observer
from neural_geometry.tomographic_surrogate_dataset import build_surrogate_dataset


def _sample_readout(scan_id: str) -> dict[str, object]:
    rows = []
    panels = [
        ("weekdays_v0", "known_geometry_positive", "lexical_cycle", True, 0.7),
        ("weekdays_shuffled_labels_v0", "shuffled_control", "lexical_cycle", False, -0.1),
        (
            "months_offset_addition_multitemplate_v0",
            "operation_probe_positive",
            "operation_result_geometry",
            scan_id.lower().find("z2") >= 0,
            0.2 if scan_id.lower().find("z2") >= 0 else -0.05,
        ),
        (
            "months_offset_addition_multitemplate_answered_v0",
            "answer_visible_upper_bound",
            "answer_identity_geometry",
            True,
            0.8,
        ),
    ]
    for model_index, model in enumerate(["pythia70m", "pythia410m", "pythia12b"]):
        for panel_index, (panel, role, family, passed, spearman) in enumerate(panels):
            rows.append(
                {
                    "frame_id": f"{model}__{panel}__{scan_id}",
                    "model_key": model,
                    "prompt_set_id": panel,
                    "role": role,
                    "panel_family": family,
                    "run_id": f"run_{model}_{panel}_{scan_id}",
                    "layer_indices": [panel_index],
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
        "scan_id": scan_id,
        "planned_observer_frame_count": len(rows),
        "observed_frame_count": len(rows),
        "missing_frame_count": 0,
        "exploratory_gate_pass_count": sum(1 for row in rows if row["exploratory_gate_passed"] is True),
        "exploratory_gate_fail_count": sum(1 for row in rows if row["exploratory_gate_passed"] is False),
        "rows": rows,
        "missing_frames": [],
    }


def _sample_dataset_and_contract() -> tuple[dict[str, object], dict[str, object]]:
    dataset = build_surrogate_dataset(
        repo_root=Path.cwd(),
        readouts=[
            _sample_readout("pythia_family_baseline_tomographic_scan_v0"),
            _sample_readout("pythia_family_z2_regional_tomology_v0"),
        ],
        zoom_targets={
            "schema_version": "sno.tomographic_zoom_targets.v0",
            "targets": [
                {
                    "zoom_target_id": "stable_known_geometry_landmarks_v0",
                    "priority": "high",
                    "prompt_panels": ["weekdays_v0"],
                }
            ],
        },
    )
    baseline = build_baseline_observer(dataset=dataset)
    contract = build_training_contract(dataset=dataset, baseline_report=baseline)
    return dataset, contract


def _sample_reports() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    dataset, contract = _sample_dataset_and_contract()
    baseline = build_baseline_observer(dataset=dataset)
    run = build_training_run(dataset=dataset, contract=contract, hidden_units=8, epochs=8)
    return dataset, baseline, run


def test_mlp_baseline_run_is_metadata_only_and_validates() -> None:
    dataset, contract = _sample_dataset_and_contract()
    run = build_mlp_baseline_run(dataset=dataset, contract=contract, hidden_units=8, epochs=8)
    assert run["runner"]["runner_id"] == MLP_BASELINE_RUNNER_ID
    assert run["runner"]["weights_rendered"] is False
    assert run["runner"]["raw_feature_vectors_rendered"] is False
    assert run["grouped_split_reports"]["leave_one_family_out"]
    validation = validate_mlp_baseline_run(run)
    assert validation["valid"] is True


def test_mlp_baseline_validator_fails_closed_on_payload_or_wrong_runner() -> None:
    dataset, contract = _sample_dataset_and_contract()
    run = build_mlp_baseline_run(dataset=dataset, contract=contract, hidden_units=8, epochs=8)

    bad_runner = copy.deepcopy(run)
    bad_runner["runner"]["runner_id"] = "not_the_mlp_baseline"
    validation = validate_mlp_baseline_run(bad_runner)
    assert validation["valid"] is False
    assert "unexpected_runner_id" in validation["errors"]

    bad_payload = copy.deepcopy(run)
    bad_payload["runner"]["weights_rendered"] = True
    validation = validate_mlp_baseline_run(bad_payload)
    assert validation["valid"] is False
    assert "raw_or_weight_payload_rendered" in validation["errors"]


def test_comparison_binds_and_rejects_invalid_mlp_baseline() -> None:
    dataset, baseline, mfkan_run = _sample_reports()
    _, contract = _sample_dataset_and_contract()
    mlp_run = build_mlp_baseline_run(dataset=dataset, contract=contract, hidden_units=8, epochs=8)

    comparison = build_comparison(
        baseline_report=baseline,
        mfkan_run=mfkan_run,
        mlp_baseline_run=mlp_run,
    )
    assert comparison["mlp_baseline_comparison"]["provided"] is True
    assert comparison["mlp_baseline_comparison"]["validation"]["valid"] is True
    assert "deltas_mfkan_minus_mlp" in comparison["mlp_baseline_comparison"]

    bad = copy.deepcopy(mlp_run)
    bad["runner"]["runner_id"] = "tampered"
    with pytest.raises(ValueError, match="invalid MLP baseline"):
        build_comparison(
            baseline_report=baseline,
            mfkan_run=mfkan_run,
            mlp_baseline_run=bad,
        )


def test_default_comparison_records_fail_closed_absence_of_mlp_baseline() -> None:
    _, baseline, mfkan_run = _sample_reports()
    comparison = build_comparison(baseline_report=baseline, mfkan_run=mfkan_run)
    assert comparison["mlp_baseline_comparison"]["provided"] is False
    assert comparison["mlp_baseline_comparison"]["fail_closed"] is True
