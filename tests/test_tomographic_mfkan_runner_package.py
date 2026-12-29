from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.tomographic_mfkan_ablation import build_ablation_report
from neural_geometry.tomographic_mfkan_comparison import build_comparison
from neural_geometry.tomographic_mfkan_runner_package import build_runner_package, package_main, validate_main, validate_runner_package
from neural_geometry.tomographic_mfkan_training_contract import build_training_contract
from neural_geometry.tomographic_mfkan_training_runner import build_training_run
from neural_geometry.tomographic_surrogate_baseline import build_baseline_observer
from neural_geometry.tomographic_surrogate_dataset import build_surrogate_dataset


def readout(scan_id: str, z2: bool) -> dict[str, object]:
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


def artifacts() -> tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object], dict[str, object], dict[str, object]]:
    dataset = build_surrogate_dataset(repo_root=Path.cwd(), readouts=[readout("pythia_family_baseline_tomographic_scan_v0", False), readout("pythia_family_z2_regional_tomology_v0", True)], zoom_targets={"schema_version": "sno.tomographic_zoom_targets.v0", "targets": []})
    baseline = build_baseline_observer(dataset=dataset)
    contract = build_training_contract(dataset=dataset, baseline_report=baseline)
    run = build_training_run(dataset=dataset, contract=contract, hidden_units=8, epochs=4)
    comparison = build_comparison(baseline_report=baseline, mfkan_run=run)
    ablation = build_ablation_report(dataset=dataset, contract=contract, hidden_units=8, epochs=4)
    return dataset, baseline, contract, run, comparison, ablation


def test_runner_package_summarizes_valid_sources_without_payloads() -> None:
    package = build_runner_package(**dict(zip(["dataset", "baseline", "contract", "training_run", "comparison", "ablation"], artifacts(), strict=True)))
    serialized = json.dumps(package, sort_keys=True)

    assert package["schema_version"] == "sno.tomographic_mfkan_runner_package.v0"
    assert package["decision_summary"]["package_decision"] in {"ready_for_limited_z3_planning", "hold_for_remediation"}
    assert package["source_validations"]["surrogate_dataset"]["valid"] is True
    assert "prompt_text" not in serialized


def test_runner_package_directory_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    names = ["dataset", "baseline", "contract", "training_run", "comparison", "ablation"]
    paths = {}
    for name, artifact in zip(names, artifacts(), strict=True):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
        paths[name] = path
    output_dir = tmp_path / "package"

    package_main([
        "--repo-root", str(Path.cwd()),
        "--dataset", str(paths["dataset"]),
        "--baseline-report", str(paths["baseline"]),
        "--contract", str(paths["contract"]),
        "--training-run", str(paths["training_run"]),
        "--comparison", str(paths["comparison"]),
        "--ablation", str(paths["ablation"]),
        "--output-dir", str(output_dir),
    ])
    validate_main(["--report-dir", str(output_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (output_dir / "runner_package.json").exists()
    assert (output_dir / "runner_package.md").exists()
    assert validate_runner_package(output_dir)["valid"] is True


def test_runner_package_validator_rejects_payload_marker(tmp_path: Path) -> None:
    package = build_runner_package(**dict(zip(["dataset", "baseline", "contract", "training_run", "comparison", "ablation"], artifacts(), strict=True)))
    output_dir = tmp_path / "package"
    output_dir.mkdir()
    (output_dir / "runner_package.json").write_text(json.dumps(package | {"bad": "prompt_text"}, indent=2, sort_keys=True) + "\n")
    (output_dir / "runner_package.md").write_text("# Package\n")
    (output_dir / "manifest.json").write_text(json.dumps({"schema_version": "x"}) + "\n")

    validation = validate_runner_package(output_dir)

    assert validation["valid"] is False
    assert "prohibited_marker:prompt_text" in validation["errors"]
