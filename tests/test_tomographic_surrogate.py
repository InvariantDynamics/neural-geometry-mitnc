from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.tomographic_surrogate_baseline import (
    BASELINE_SCHEMA_VERSION,
    build_baseline_observer,
    main as baseline_main,
    validate_baseline_observer,
    validate_main as validate_baseline_main,
)
from neural_geometry.tomographic_surrogate_dataset import (
    DATASET_SCHEMA_VERSION,
    build_surrogate_dataset,
    main as dataset_main,
    validate_main as validate_dataset_main,
    validate_surrogate_dataset,
)


def sample_readout() -> dict[str, object]:
    rows = []
    panels = [
        ("weekdays_v0", "known_geometry_positive", "lexical_cycle", True, 0.7),
        ("weekdays_shuffled_labels_v0", "shuffled_control", "lexical_cycle", False, -0.1),
        ("months_offset_addition_multitemplate_v0", "operation_probe_positive", "operation_result_geometry", False, -0.05),
        ("months_offset_addition_multitemplate_answered_v0", "answer_visible_upper_bound", "answer_identity_geometry", True, 0.8),
        (
            "months_offset_addition_multitemplate_answered_shuffled_labels_v0",
            "shuffled_control",
            "answer_identity_geometry",
            False,
            0.0,
        ),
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
            {
                "zoom_target_id": "stable_known_geometry_landmarks_v0",
                "priority": "high",
                "prompt_panels": ["weekdays_v0"],
            },
            {
                "zoom_target_id": "operation_probe_null_boundary_v0",
                "priority": "high",
                "prompt_panels": ["months_offset_addition_multitemplate_v0"],
            },
        ],
    }


def test_surrogate_dataset_builds_metadata_rows_with_zoom_membership() -> None:
    dataset = build_surrogate_dataset(repo_root=Path.cwd(), readouts=[sample_readout()], zoom_targets=sample_zoom_targets())

    assert dataset["schema_version"] == DATASET_SCHEMA_VERSION
    assert dataset["row_count"] == 15
    rows = dataset["rows"]
    assert rows[0]["resolution_level"] == "Z1_COARSE_MORPHOLOGY"
    assert rows[0]["model_scale_rank"] is not None
    assert rows[0]["normalized_layer_depth"] is not None
    weekday_rows = [row for row in rows if row["prompt_set_id"] == "weekdays_v0"]
    assert weekday_rows[0]["zoom_target_membership"] == ["stable_known_geometry_landmarks_v0"]
    assert validate_surrogate_dataset(dataset)["valid"] is True


def test_baseline_observer_reports_simple_controls_and_grouped_splits() -> None:
    dataset = build_surrogate_dataset(repo_root=Path.cwd(), readouts=[sample_readout()], zoom_targets=sample_zoom_targets())
    report = build_baseline_observer(dataset=dataset)

    assert report["schema_version"] == BASELINE_SCHEMA_VERSION
    names = {observer["observer_name"] for observer in report["observer_reports"]}
    assert "majority_pass_rate" in names
    assert "role_rate" in names
    assert "nearest_centroid_numeric" in names
    assert report["grouped_split_reports"]["leave_one_model_out_role_rate"]
    assert validate_baseline_observer(report)["valid"] is True


def test_surrogate_dataset_and_baseline_cli_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    readout = tmp_path / "readout.json"
    targets = tmp_path / "targets.json"
    dataset = tmp_path / "dataset.json"
    baseline = tmp_path / "baseline.json"
    readout.write_text(json.dumps(sample_readout(), indent=2, sort_keys=True) + "\n")
    targets.write_text(json.dumps(sample_zoom_targets(), indent=2, sort_keys=True) + "\n")

    dataset_main(["--repo-root", str(Path.cwd()), "--readout", str(readout), "--zoom-targets", str(targets), "--output", str(dataset)])
    validate_dataset_main(["--dataset", str(dataset)])
    baseline_main(["--repo-root", str(Path.cwd()), "--dataset", str(dataset), "--output", str(baseline)])
    validate_baseline_main(["--report", str(baseline)])

    stdout = capsys.readouterr().out
    assert '"valid": true' in stdout
    assert json.loads(dataset.read_text())["row_count"] == 15
    assert json.loads(baseline.read_text())["source_row_count"] == 15
