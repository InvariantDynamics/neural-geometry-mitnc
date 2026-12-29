from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.tomographic_mfkan_ablation import ABLATION_SCHEMA_VERSION, build_ablation_report, main, validate_ablation_report, validate_main
from neural_geometry.tomographic_mfkan_training_contract import build_training_contract
from neural_geometry.tomographic_surrogate_baseline import build_baseline_observer
from neural_geometry.tomographic_surrogate_dataset import build_surrogate_dataset


def sample_readout(scan_id: str, z2: bool) -> dict[str, object]:
    rows = []
    panels = [
        ("weekdays_v0", "known_geometry_positive", "lexical_cycle", True, 0.7),
        ("weekdays_shuffled_labels_v0", "shuffled_control", "lexical_cycle", False, -0.1),
        ("months_offset_addition_multitemplate_v0", "operation_probe_positive", "operation_result_geometry", z2, 0.2 if z2 else -0.05),
        ("months_offset_addition_multitemplate_answered_v0", "answer_visible_upper_bound", "answer_identity_geometry", True, 0.8),
    ]
    for model_index, model in enumerate(["pythia70m", "pythia410m", "pythia12b"]):
        for panel_index, (panel, role, family, passed, spearman) in enumerate(panels):
            rows.append({"frame_id": f"{model}__{panel}__{scan_id}", "model_key": model, "prompt_set_id": panel, "role": role, "panel_family": family, "run_id": f"run_{model}_{panel}_{scan_id}", "layer_indices": [panel_index], "exploratory_gate_passed": passed, "best_metric": {"layer_index": model_index + panel_index, "metric": "euclidean_distance", "observed_spearman": spearman, "permutation_percentile": 1.0 if passed else 0.1, "passed_exploratory_gate": passed}, "prompt_payload_persisted": False, "raw_payload_content_rendered": False})
    return {"schema_version": "sno.tomographic_scan_readout.v0", "scan_id": scan_id, "planned_observer_frame_count": len(rows), "observed_frame_count": len(rows), "missing_frame_count": 0, "exploratory_gate_pass_count": sum(1 for r in rows if r["exploratory_gate_passed"]), "exploratory_gate_fail_count": sum(1 for r in rows if not r["exploratory_gate_passed"]), "rows": rows, "missing_frames": []}


def sample_dataset_contract() -> tuple[dict[str, object], dict[str, object]]:
    dataset = build_surrogate_dataset(repo_root=Path.cwd(), readouts=[sample_readout("pythia_family_baseline_tomographic_scan_v0", False), sample_readout("pythia_family_z2_regional_tomology_v0", True)], zoom_targets={"schema_version": "sno.tomographic_zoom_targets.v0", "targets": []})
    baseline = build_baseline_observer(dataset=dataset)
    return dataset, build_training_contract(dataset=dataset, baseline_report=baseline)


def test_mfkan_ablation_report_is_metadata_only_and_complete() -> None:
    dataset, contract = sample_dataset_contract()
    report = build_ablation_report(dataset=dataset, contract=contract, hidden_units=8, epochs=4)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == ABLATION_SCHEMA_VERSION
    assert len(report["ablation_rows"]) == 6
    assert {row["ablation_id"] for row in report["ablation_rows"]} >= {"remove_role", "numeric_only", "categorical_only"}
    assert report["decision_gate"]["status"] in {"requires_larger_z3_dataset", "eligible_for_limited_runner_package"}
    assert "prompt_text" not in serialized
    assert validate_ablation_report(report)["valid"] is True


def test_mfkan_ablation_validator_rejects_payload_marker() -> None:
    dataset, contract = sample_dataset_contract()
    report = build_ablation_report(dataset=dataset, contract=contract, hidden_units=8, epochs=4)
    report["payload"] = "prompt_text"

    validation = validate_ablation_report(report)

    assert validation["valid"] is False
    assert "prohibited_marker:prompt_text" in validation["errors"]


def test_mfkan_ablation_cli_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    dataset, contract = sample_dataset_contract()
    dataset_path = tmp_path / "dataset.json"
    contract_path = tmp_path / "contract.json"
    output_path = tmp_path / "ablation.json"
    dataset_path.write_text(json.dumps(dataset, indent=2, sort_keys=True) + "\n")
    contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")

    main(["--repo-root", str(Path.cwd()), "--dataset", str(dataset_path), "--contract", str(contract_path), "--output", str(output_path), "--hidden-units", "8", "--epochs", "4"])
    validate_main(["--report", str(output_path)])

    output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in output
    assert len(payload["ablation_rows"]) == 6
