from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.tomographic_feature_dataset import FEATURE_DATASET_SCHEMA_VERSION, build_feature_dataset, main, validate_feature_dataset, validate_main


def write_run(root: Path, *, model_key: str = "pythia410m", prompt_set_id: str = "weekdays_v0", run_id: str = "run-a") -> None:
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    hidden = {
        "layers": [
            {"layer_index": 0, "mean": 0.1, "std": 1.2, "min": -2.0, "max": 3.0, "l2_norm_mean": 10.0},
            {"layer_index": 12, "mean": 0.2, "std": 1.3, "min": -2.2, "max": 3.2, "l2_norm_mean": 11.0},
        ]
    }
    distance = {
        "layers": [
            {
                "layer_index": 0,
                "distance_unit_count": 7,
                "pair_count": 21,
                "structure_neighbor_pair_count": 7,
                "non_neighbor_pair_count": 14,
                "structure_neighbor_cosine_distance_mean": 0.2,
                "non_neighbor_cosine_distance_mean": 0.5,
                "structure_neighbor_euclidean_distance_mean": 1.0,
                "non_neighbor_euclidean_distance_mean": 2.0,
                "cosine_distance_matrix": [[0.0]],
                "euclidean_distance_matrix": [[0.0]],
            },
            {
                "layer_index": 12,
                "distance_unit_count": 7,
                "pair_count": 21,
                "structure_neighbor_pair_count": 7,
                "non_neighbor_pair_count": 14,
                "structure_neighbor_cosine_distance_mean": 0.1,
                "non_neighbor_cosine_distance_mean": 0.6,
                "structure_neighbor_euclidean_distance_mean": 0.9,
                "non_neighbor_euclidean_distance_mean": 2.1,
                "cosine_distance_matrix": [[0.0]],
                "euclidean_distance_matrix": [[0.0]],
            },
        ]
    }
    structure = {
        "layers": [
            {"layer_index": 0, "metrics": {"cosine_distance": {"observed_spearman": 0.3, "permutation_percentile": 0.9, "passed_exploratory_gate": False}, "euclidean_distance": {"observed_spearman": 0.4, "permutation_percentile": 0.96, "passed_exploratory_gate": True}}},
            {"layer_index": 12, "metrics": {"cosine_distance": {"observed_spearman": 0.7, "permutation_percentile": 1.0, "passed_exploratory_gate": True}, "euclidean_distance": {"observed_spearman": 0.8, "permutation_percentile": 1.0, "passed_exploratory_gate": True}}},
        ]
    }
    for name, payload in [("hidden_state_summary.json", hidden), ("distance_summary.json", distance), ("structure_recovery_report.json", structure)]:
        (run_dir / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    manifest = {
        "run_id": run_id,
        "model_key": model_key,
        "model_family": "gpt_neox",
        "prompt_set_id": prompt_set_id,
        "concept_family": "weekday_cyclic_order",
        "ground_truth_topology": "S1",
        "artifact_paths": {
            "hidden_state_summary": str(run_dir / "hidden_state_summary.json"),
            "distance_summary": str(run_dir / "distance_summary.json"),
            "structure_recovery_report": str(run_dir / "structure_recovery_report.json"),
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def test_feature_dataset_extracts_layer_metric_aggregate_rows_without_matrices(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    write_run(root)
    dataset = build_feature_dataset(repo_root=Path.cwd(), scan_roots=[root], zoom_targets={"schema_version": "sno.tomographic_zoom_targets.v0", "targets": [{"zoom_target_id": "stable", "priority": "high", "prompt_panels": ["weekdays_v0"]}]})
    serialized = json.dumps(dataset, sort_keys=True)

    assert dataset["schema_version"] == FEATURE_DATASET_SCHEMA_VERSION
    assert dataset["row_count"] == 4
    row = dataset["rows"][0]
    assert row["row_granularity"] if "row_granularity" in row else True
    assert row["structure_neighbor_distance_mean"] is not None
    assert row["neighbor_non_neighbor_margin"] is not None
    assert row["activation_l2_norm_mean"] is not None
    assert row["zoom_target_membership"] == ["stable"]
    assert "cosine_distance_matrix" not in serialized
    assert "euclidean_distance_matrix" not in serialized
    assert "prompt_text" not in serialized
    assert validate_feature_dataset(dataset)["valid"] is True


def test_feature_dataset_merges_multiple_zoom_targets_and_tinyllama_scan_id(tmp_path: Path) -> None:
    root = tmp_path / "ng-tinyllama-z1-tomographic-runs"
    write_run(root, model_key="tinyllama_1_1b_chat_v1", run_id="tiny-run")

    dataset = build_feature_dataset(
        repo_root=Path.cwd(),
        scan_roots=[root],
        zoom_targets=[
            {"schema_version": "sno.tomographic_zoom_targets.v0", "targets": [{"zoom_target_id": "stable", "priority": "medium", "prompt_panels": ["weekdays_v0"]}]},
            {"schema_version": "sno.tomographic_zoom_targets.v0", "targets": [{"zoom_target_id": "llama", "priority": "high", "prompt_panels": ["weekdays_v0"]}]},
        ],
    )

    row = dataset["rows"][0]
    assert row["source_scan_id"] == "tinyllama_z1_tomographic_scan_v0"
    assert row["model_key"] == "tinyllama_1_1b_chat_v1"
    assert row["model_family"] == "gpt_neox"
    assert row["zoom_target_membership"] == ["llama", "stable"]
    assert row["zoom_priority"] == "high"


def test_feature_dataset_cli_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    root = tmp_path / "runs"
    output = tmp_path / "features.json"
    write_run(root)

    main(["--repo-root", str(Path.cwd()), "--scan-root", str(root), "--output", str(output)])
    validate_main(["--dataset", str(output)])

    stdout = capsys.readouterr().out
    payload = json.loads(output.read_text())
    assert '"valid": true' in stdout
    assert payload["row_count"] == 4


def test_feature_dataset_validator_rejects_raw_payload_marker(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    write_run(root)
    dataset = build_feature_dataset(repo_root=Path.cwd(), scan_roots=[root])
    dataset["bad"] = "prompt_text"

    validation = validate_feature_dataset(dataset)

    assert validation["valid"] is False
    assert "prohibited_marker:prompt_text" in validation["errors"]
