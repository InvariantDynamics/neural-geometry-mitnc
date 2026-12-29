from __future__ import annotations

import copy
import json
from pathlib import Path

from neural_geometry.tomographic_mfkan_comparison import (
    COMPARISON_SCHEMA_VERSION,
    build_comparison,
    build_sparsity_comparison,
    main,
    validate_comparison,
    validate_main,
)
from neural_geometry.tomographic_mfkan_training_contract import build_training_contract
from neural_geometry.tomographic_mfkan_training_runner import build_training_run
from neural_geometry.tomographic_mlp_baseline import build_mlp_baseline_run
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


def sample_reports() -> tuple[dict[str, object], dict[str, object]]:
    dataset = build_surrogate_dataset(
        repo_root=Path.cwd(),
        readouts=[sample_readout("pythia_family_baseline_tomographic_scan_v0", "Z1"), sample_readout("pythia_family_z2_regional_tomology_v0", "Z2")],
        zoom_targets=sample_zoom_targets(),
    )
    baseline = build_baseline_observer(dataset=dataset)
    contract = build_training_contract(dataset=dataset, baseline_report=baseline)
    run = build_training_run(dataset=dataset, contract=contract, hidden_units=8, epochs=8)
    return baseline, run


def test_mfkan_comparison_blocks_escalation_when_grouped_baselines_not_beaten() -> None:
    baseline, run = sample_reports()
    report = build_comparison(baseline_report=baseline, mfkan_run=run)

    assert report["schema_version"] == COMPARISON_SCHEMA_VERSION
    assert report["decision_gate"]["passed"] is False
    assert report["decision_gate"]["decision"] == "hold_mfkan_as_diagnostic_runner"
    assert "primary_accuracy_minus_role_rate" in report["deltas"]
    assert report["mfkan_grouped_split_summary"]["leave_one_family_out_count"] > 0
    assert validate_comparison(report)["valid"] is True


def test_sparsity_comparison_runs_variants_against_grouped_and_mlp_gates() -> None:
    dataset = build_surrogate_dataset(
        repo_root=Path.cwd(),
        readouts=[
            sample_readout("pythia_family_baseline_tomographic_scan_v0", "Z1"),
            sample_readout("pythia_family_z2_regional_tomology_v0", "Z2"),
        ],
        zoom_targets=sample_zoom_targets(),
    )
    baseline = build_baseline_observer(dataset=dataset)
    contract = build_training_contract(dataset=dataset, baseline_report=baseline)
    report = build_sparsity_comparison(
        dataset=dataset,
        contract=contract,
        baseline_report=baseline,
        variants={
            "baseline": {},
            "capped": {"firing_rate_cap": 0.5, "firing_rate_cap_weight": 5.0},
            "bernoulli": {"objective": "binary_cross_entropy"},
        },
        hidden_units=8,
        epochs=4,
    )
    assert report["schema_version"] == "sno.tomographic_mfkan_sparsity_comparison.v0"
    assert report["variant_order"] == ["baseline", "capped", "bernoulli"]
    assert report["variants"]["baseline"]["decision_gate"]["passed"] is False
    assert report["variants"]["baseline"]["mlp_baseline_comparison"]["provided"] is True
    assert report["variants"]["capped"]["validation"]["valid"] is True
    assert report["variants"]["capped"]["max_hidden_firing_rate"] >= 0.0
    assert report["variants"]["bernoulli"]["validation"]["valid"] is True


def test_mfkan_comparison_validator_rejects_payload_markers() -> None:
    baseline, run = sample_reports()
    report = build_comparison(baseline_report=baseline, mfkan_run=run)
    report["raw"] = "prompt_text"

    validation = validate_comparison(report)

    assert validation["valid"] is False
    assert "prohibited_marker:prompt_text" in validation["errors"]


def test_mfkan_comparison_can_pass_when_grouped_checks_exceed_baselines_and_mlp() -> None:
    dataset = build_surrogate_dataset(
        repo_root=Path.cwd(),
        readouts=[
            sample_readout("pythia_family_baseline_tomographic_scan_v0", "Z1"),
            sample_readout("pythia_family_z2_regional_tomology_v0", "Z2"),
        ],
        zoom_targets=sample_zoom_targets(),
    )
    baseline = build_baseline_observer(dataset=dataset)
    contract = build_training_contract(dataset=dataset, baseline_report=baseline)
    run = build_training_run(dataset=dataset, contract=contract, hidden_units=8, epochs=8)
    mlp_run = build_mlp_baseline_run(dataset=dataset, contract=contract, hidden_units=8, epochs=8)

    baseline = copy.deepcopy(baseline)
    run = copy.deepcopy(run)
    mlp_run = copy.deepcopy(mlp_run)
    for item in baseline["observer_reports"]:
        if item["observer_name"] == "role_rate":
            item["accuracy"] = 0.1
        if item["observer_name"] == "panel_family_rate":
            item["accuracy"] = 0.1
    run["primary_split"]["evaluation"]["accuracy"] = 1.0
    for split_key in (
        "leave_one_model_out",
        "leave_one_family_out",
        "leave_one_prompt_panel_out_limited",
    ):
        for report in run["grouped_split_reports"][split_key]:
            report["evaluation"]["accuracy"] = 1.0
    for split_key in ("leave_one_model_out", "leave_one_family_out"):
        for report in mlp_run["grouped_split_reports"][split_key]:
            report["evaluation"]["accuracy"] = 0.5

    # Without explicit MLP baseline, gate must fail closed even when simple baselines lose
    without_mlp = build_comparison(baseline_report=baseline, mfkan_run=run)
    assert without_mlp["decision_gate"]["passed"] is False
    assert without_mlp["decision_gate"]["checks"]["mlp_baseline_provided"] is False

    # With valid MLP baseline that outperforms or ties MFKAN, gate must also fail closed
    stronger_mlp = copy.deepcopy(mlp_run)
    for report in stronger_mlp["grouped_split_reports"]["leave_one_model_out"]:
        report["evaluation"]["accuracy"] = 1.0
    tied_mlp = build_comparison(
        baseline_report=baseline, mfkan_run=run, mlp_baseline_run=stronger_mlp
    )
    assert tied_mlp["decision_gate"]["passed"] is False
    assert tied_mlp["decision_gate"]["checks"]["grouped_model_beats_mlp_baseline"] is False

    # Only when MFKAN beats both leakage-sensitive baselines AND the explicit MLP baseline does it pass
    comparison = build_comparison(
        baseline_report=baseline, mfkan_run=run, mlp_baseline_run=mlp_run
    )
    assert comparison["decision_gate"]["passed"] is True
    assert comparison["decision_gate"]["decision"] == "eligible_for_next_surrogate_ablation"


def test_mfkan_comparison_cli_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    baseline, run = sample_reports()
    baseline_path = tmp_path / "baseline.json"
    run_path = tmp_path / "run.json"
    output_path = tmp_path / "comparison.json"
    baseline_path.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n")
    run_path.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n")

    main(["--repo-root", str(Path.cwd()), "--baseline-report", str(baseline_path), "--mfkan-run", str(run_path), "--output", str(output_path)])
    validate_main(["--report", str(output_path)])

    output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in output
    assert payload["decision_gate"]["decision"] == "hold_mfkan_as_diagnostic_runner"
