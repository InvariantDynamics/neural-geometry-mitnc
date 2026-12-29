from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.tomographic_mfkan_training_contract import build_training_contract
from neural_geometry.tomographic_mfkan_training_runner import RUN_SCHEMA_VERSION, build_training_run, main, validate_main, validate_training_run
from neural_geometry.tomographic_surrogate_baseline import build_baseline_observer
from neural_geometry.tomographic_surrogate_dataset import build_surrogate_dataset


def sample_readout(scan_id: str, resolution: str) -> dict[str, object]:
    rows = []
    panels = [
        ("weekdays_v0", "known_geometry_positive", "lexical_cycle", True, 0.7),
        ("weekdays_shuffled_labels_v0", "shuffled_control", "lexical_cycle", False, -0.1),
        ("months_offset_addition_multitemplate_v0", "operation_probe_positive", "operation_result_geometry", resolution == "Z2", 0.2 if resolution == "Z2" else -0.05),
        ("months_offset_addition_multitemplate_answered_v0", "answer_visible_upper_bound", "answer_identity_geometry", True, 0.8),
    ]
    for model_index, model in enumerate(["pythia70m", "pythia410m", "pythia12b"]):
        for panel_index, (panel, role, family, passed, spearman) in enumerate(panels):
            rows.append({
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
            })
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


def sample_zoom_targets() -> dict[str, object]:
    return {"schema_version": "sno.tomographic_zoom_targets.v0", "targets": [{"zoom_target_id": "stable_known_geometry_landmarks_v0", "priority": "high", "prompt_panels": ["weekdays_v0"]}]}


def sample_dataset_and_contract() -> tuple[dict[str, object], dict[str, object]]:
    dataset = build_surrogate_dataset(
        repo_root=Path.cwd(),
        readouts=[sample_readout("pythia_family_baseline_tomographic_scan_v0", "Z1"), sample_readout("pythia_family_z2_regional_tomology_v0", "Z2")],
        zoom_targets=sample_zoom_targets(),
    )
    baseline = build_baseline_observer(dataset=dataset)
    contract = build_training_contract(dataset=dataset, baseline_report=baseline)
    return dataset, contract


def test_tomographic_mfkan_training_run_is_diagnostic_and_metadata_only() -> None:
    dataset, contract = sample_dataset_and_contract()
    report = build_training_run(dataset=dataset, contract=contract, hidden_units=8, epochs=8)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == RUN_SCHEMA_VERSION
    assert report["runner"]["implementation_status"] == "diagnostic_training_runner"
    assert report["runner"]["weights_rendered"] is False
    assert report["runner"]["raw_feature_vectors_rendered"] is False
    assert report["primary_split"]["split_id"] == "train_z1_test_z2"
    assert report["primary_split"]["evaluation_row_count"] > 0
    assert report["primary_split"]["basis_credit_summary"]["spline"]["neuron_count"] > 0
    assert report["grouped_split_reports"]["leave_one_model_out"]
    assert report["grouped_split_reports"]["leave_one_family_out"]
    assert "prompt_text" not in serialized
    assert ".safetensors" not in serialized
    assert validate_training_run(report)["valid"] is True


def test_tomographic_mfkan_training_run_accepts_sparse_basis_and_firing_cap_config() -> None:
    dataset, contract = sample_dataset_and_contract()
    report = build_training_run(
        dataset=dataset,
        contract=contract,
        hidden_units=8,
        epochs=8,
        hidden_sparsity_l1=0.01,
        firing_rate_cap=0.5,
        firing_rate_cap_weight=0.1,
    )
    assert report["training_parameters"]["hidden_sparsity_l1"] == 0.01
    assert report["training_parameters"]["firing_rate_cap"] == 0.5
    assert report["training_parameters"]["firing_rate_cap_weight"] == 0.1
    assert report["primary_split"]["training"]["hidden_sparsity_l1"] == 0.01
    assert report["primary_split"]["training"]["firing_rate_cap"] == 0.5
    assert report["primary_split"]["training"]["max_hidden_firing_rate"] >= 0.0
    assert validate_training_run(report)["valid"] is True


def test_tomographic_mfkan_training_run_supports_bernoulli_objective() -> None:
    dataset, contract = sample_dataset_and_contract()
    report = build_training_run(
        dataset=dataset,
        contract=contract,
        hidden_units=8,
        epochs=8,
        objective="binary_cross_entropy",
    )
    assert report["training_parameters"]["objective"] == "binary_cross_entropy"
    assert report["primary_split"]["training"]["objective"] == "binary_cross_entropy"
    assert report["runner"]["architecture"]["objective"] == "binary_cross_entropy"
    assert validate_training_run(report)["valid"] is True


def test_tomographic_mfkan_training_run_supports_nested_calibration() -> None:
    dataset, contract = sample_dataset_and_contract()
    for method in ("nested_platt", "nested_isotonic"):
        report = build_training_run(
            dataset=dataset,
            contract=contract,
            hidden_units=8,
            epochs=8,
            objective="binary_cross_entropy",
            calibration_method=method,
        )
        training = report["primary_split"]["training"]
        assert training["calibration_method"] == method
        assert training["calibration_source"] == "nested_holdout"
        assert training["calibration_sample_count"] >= 1
        assert validate_training_run(report)["valid"] is True


def test_isotonic_calibration_is_monotone_and_bounded() -> None:
    from neural_geometry.tomographic_mfkan_training_runner import (
        _apply_isotonic_calibration,
        _fit_isotonic_calibration,
    )

    raw = [0.0, 1.0, 2.0, 3.0]
    targets = [0.0, 1.0, 0.0, 1.0]
    thresholds, values = _fit_isotonic_calibration(raw, targets)
    assert thresholds == sorted(thresholds)
    assert all(values[i] <= values[i + 1] + 1e-12 for i in range(len(values) - 1))
    probs = _apply_isotonic_calibration([-1.0, 0.5, 2.5, 9.0], thresholds, values)
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
    assert probs[0] <= probs[1] <= probs[2] <= probs[3]


def test_tomographic_mfkan_training_run_validator_rejects_payload_markers() -> None:
    dataset, contract = sample_dataset_and_contract()
    report = build_training_run(dataset=dataset, contract=contract, hidden_units=8, epochs=4)
    report["runner"]["weights_rendered"] = True

    validation = validate_training_run(report)

    assert validation["valid"] is False
    assert "raw_or_weight_payload_rendered" in validation["errors"]


def test_tomographic_mfkan_training_run_cli_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    dataset, contract = sample_dataset_and_contract()
    dataset_path = tmp_path / "dataset.json"
    contract_path = tmp_path / "contract.json"
    report_path = tmp_path / "run.json"
    dataset_path.write_text(json.dumps(dataset, indent=2, sort_keys=True) + "\n")
    contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")

    main(["--repo-root", str(Path.cwd()), "--dataset", str(dataset_path), "--contract", str(contract_path), "--output", str(report_path), "--hidden-units", "8", "--epochs", "4"])
    validate_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["runner"]["hidden_units"] == 8
