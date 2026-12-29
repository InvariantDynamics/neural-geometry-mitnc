from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.tomographic_scan import (
    SCAN_PLAN_SCHEMA_VERSION,
    SCAN_READOUT_SCHEMA_VERSION,
    build_scan_plan,
    build_scan_readout,
    plan_main,
    regional_dense_layer_indices,
    readout_main,
    validate_plan_main,
    validate_scan_plan,
)


def test_build_scan_plan_covers_pythia_family_panels_without_payloads(tmp_path: Path) -> None:
    plan = build_scan_plan(
        repo_root=Path.cwd(),
        model_keys=["pythia70m", "pythia12b"],
        prompt_set_ids=["weekdays_v0", "weekdays_shuffled_labels_v0"],
        hf_hub_cache=tmp_path / "hf-cache",
    )
    serialized = json.dumps(plan, sort_keys=True).lower()

    assert plan["schema_version"] == SCAN_PLAN_SCHEMA_VERSION
    assert plan["model_count"] == 2
    assert plan["prompt_panel_count"] == 2
    assert plan["observer_frame_count"] == 4
    assert {model["model_key"] for model in plan["models"]} == {"pythia70m", "pythia12b"}
    assert {panel["role"] for panel in plan["prompt_panels"]} == {"known_geometry_positive", "shuffled_control"}
    assert all("--structure-report" in frame["command"] for frame in plan["observer_frames"])
    assert all(frame["token_position"] == "final_token" for frame in plan["observer_frames"])
    assert "prompt_text" not in serialized
    assert "logits" not in serialized
    assert "activations" not in serialized

    validation = validate_scan_plan(plan)
    assert validation["valid"] is True
    assert validation["observer_frame_count"] == 4


def test_scan_plan_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "tomographic_scan_plan.json"

    plan_main(
        [
            "--repo-root",
            str(Path.cwd()),
            "--model-keys",
            "pythia70m,pythia160m",
            "--prompt-sets",
            "weekdays_v0,weekdays_shuffled_labels_v0",
            "--output",
            str(output),
        ]
    )
    validate_plan_main(["--plan", str(output)])

    stdout = capsys.readouterr().out
    payload = json.loads(output.read_text())
    assert '"valid": true' in stdout
    assert payload["observer_frame_count"] == 4
    assert payload["models"][0]["model_key"] == "pythia70m"


def test_regional_dense_layer_policy_uses_quarter_mid_final_layers(tmp_path: Path) -> None:
    assert regional_dense_layer_indices(25) == [0, 6, 12, 18, 24]
    assert regional_dense_layer_indices(37) == [0, 9, 18, 27, 36]

    plan = build_scan_plan(
        repo_root=Path.cwd(),
        model_keys=["pythia410m", "pythia12b"],
        prompt_set_ids=["weekdays_v0"],
        resolution_level="Z2_REGIONAL_TOMOLOGY",
        layer_policy="regional_dense_layer_indices",
        hf_hub_cache=tmp_path / "hf-cache",
    )

    assert plan["resolution_level"] == "Z2_REGIONAL_TOMOLOGY"
    assert plan["layer_policy"] == "regional_dense_layer_indices"
    by_model = {frame["model_key"]: frame for frame in plan["observer_frames"]}
    assert by_model["pythia410m"]["layer_indices"] == [0, 6, 12, 18, 24]
    assert by_model["pythia12b"]["layer_indices"] == [0, 9, 18, 27, 36]
    assert "--layers 0,6,12,18,24" in by_model["pythia410m"]["command"]
    assert validate_scan_plan(plan)["layer_policy"] == "regional_dense_layer_indices"


def test_scan_readout_summarizes_existing_structure_reports_without_raw_payloads(tmp_path: Path) -> None:
    plan = build_scan_plan(
        repo_root=Path.cwd(),
        model_keys=["pythia70m"],
        prompt_set_ids=["weekdays_v0", "weekdays_shuffled_labels_v0"],
        hf_hub_cache=tmp_path / "hf-cache",
    )
    scan_root = tmp_path / "scan-runs"
    run_dir = scan_root / "smoke_test_run"
    run_dir.mkdir(parents=True)
    structure_report = {
        "schema_version": "sno.structure_recovery_report.v0",
        "exploratory_gate": {"passed": True},
        "layers": [
            {
                "layer_index": 3,
                "metrics": {
                    "cosine_distance": {
                        "observed_spearman": 0.41,
                        "permutation_percentile": 0.91,
                        "passed_exploratory_gate": False,
                    },
                    "euclidean_distance": {
                        "observed_spearman": 0.82,
                        "permutation_percentile": 0.99,
                        "passed_exploratory_gate": True,
                    },
                },
            }
        ],
    }
    structure_path = run_dir / "structure_recovery_report.json"
    structure_path.write_text(json.dumps(structure_report, indent=2, sort_keys=True) + "\n")
    manifest = {
        "run_id": "smoke_test_run",
        "model_key": "pythia70m",
        "prompt_set_id": "weekdays_v0",
        "layer_indices": [3],
        "prompt_text_persisted": False,
        "artifact_paths": {"structure_recovery_report": str(structure_path)},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    readout = build_scan_readout(plan=plan, scan_root=scan_root)
    serialized = json.dumps(readout, sort_keys=True).lower()

    assert readout["schema_version"] == SCAN_READOUT_SCHEMA_VERSION
    assert readout["observed_frame_count"] == 1
    assert readout["missing_frame_count"] == 1
    assert readout["exploratory_gate_pass_count"] == 1
    assert readout["rows"][0]["best_metric"]["metric"] == "euclidean_distance"
    assert readout["rows"][0]["best_metric"]["layer_index"] == 3
    assert readout["rows"][0]["prompt_payload_persisted"] is False
    assert readout["rows"][0]["raw_payload_content_rendered"] is False
    assert "prompt_text" not in serialized
    assert "logits" not in serialized
    assert "activations" not in serialized


def test_scan_readout_cli_writes_metadata_summary(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    plan = build_scan_plan(
        repo_root=Path.cwd(),
        model_keys=["pythia70m"],
        prompt_set_ids=["weekdays_v0"],
        hf_hub_cache=tmp_path / "hf-cache",
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    scan_root = tmp_path / "scan-runs"
    scan_root.mkdir()
    output = tmp_path / "readout.json"

    readout_main(
        [
            "--repo-root",
            str(Path.cwd()),
            "--plan",
            str(plan_path),
            "--scan-root",
            str(scan_root),
            "--output",
            str(output),
        ]
    )

    stdout = capsys.readouterr().out
    payload = json.loads(output.read_text())
    assert '"valid": true' in stdout
    assert payload["observed_frame_count"] == 0
    assert payload["missing_frame_count"] == 1
