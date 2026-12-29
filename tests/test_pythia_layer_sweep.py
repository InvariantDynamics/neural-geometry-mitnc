from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.pythia_layer_sweep import (
    build_layer_sweep_summary,
    main,
    render_markdown,
    validate_layer_sweep_package,
    validate_main,
    write_layer_sweep_package,
)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def sample_report(prompt_set_id: str, passed_sign: int) -> dict[str, object]:
    is_positive = not prompt_set_id.endswith("shuffled_labels_v0")
    return {
        "schema_version": "sno.structure_recovery_report.v0",
        "evidence_class": "EXPLORATORY_STRUCTURE_RECOVERY_SMOKE",
        "run_id": f"run_{prompt_set_id}",
        "model_key": "pythia2_8b",
        "model_id": "EleutherAI/pythia-2.8b-deduped",
        "model_revision": "revision-test",
        "prompt_set_id": prompt_set_id,
        "concept_family": prompt_set_id,
        "ground_truth_topology": "S1",
        "structure_type": "cycle" if is_positive else "shuffled_control",
        "exploratory_gate": {"passed": is_positive},
        "prompt_text_persisted": False,
        "layers": [
            {
                "layer_index": 0,
                "metrics": {
                    "cosine_distance": {
                        "observed_spearman": 0.0,
                        "permutation_percentile": 1.0,
                        "p_upper": 1.0,
                        "passed_exploratory_gate": False,
                    }
                },
            },
            {
                "layer_index": 4,
                "metrics": {
                    "cosine_distance": {
                        "observed_spearman": 0.5 * passed_sign,
                        "permutation_percentile": 1.0 if is_positive else 0.2,
                        "p_upper": 0.002 if is_positive else 0.9,
                        "passed_exploratory_gate": is_positive,
                    },
                    "euclidean_distance": {
                        "observed_spearman": 0.4 * passed_sign,
                        "permutation_percentile": 1.0 if is_positive else 0.3,
                        "p_upper": 0.002 if is_positive else 0.8,
                        "passed_exploratory_gate": is_positive,
                    },
                },
            },
        ],
    }


def sample_report_paths(tmp_path: Path) -> list[Path]:
    reports = {
        "weekdays_v0": sample_report("weekdays_v0", 1),
        "months_v0": sample_report("months_v0", 1),
        "weekdays_shuffled_labels_v0": sample_report("weekdays_shuffled_labels_v0", -1),
        "months_shuffled_labels_v0": sample_report("months_shuffled_labels_v0", -1),
    }
    paths = []
    for prompt_set_id, report in reports.items():
        path = tmp_path / prompt_set_id / "structure_recovery_report.json"
        write_json(path, report)
        paths.append(path)
    return paths


def test_build_layer_sweep_summary_selects_best_layer_without_raw_payloads(tmp_path: Path) -> None:
    summary = build_layer_sweep_summary(sample_report_paths(tmp_path))
    markdown = render_markdown(summary)
    best = summary["best_layer_metric_by_mean_separation"]

    assert summary["claim_classification"] == "pythia_layer_sweep_not_benchmark_claim"
    assert summary["raw_payload_content_rendered"] is False
    assert summary["model_keys"] == ["pythia2_8b"]
    assert summary["layers"] == [0, 4]
    assert best["layer_index"] == 4
    assert best["metric"] == "cosine_distance"
    assert best["control_pass_count"] == 0
    assert "weekdays_v0" in markdown
    assert "prompt_text" not in markdown
    assert "top_tokens" not in markdown


def test_layer_sweep_validation_rejects_payload_or_claim_markers(tmp_path: Path) -> None:
    output_dir = tmp_path / "layer_sweep"
    summary = build_layer_sweep_summary(sample_report_paths(tmp_path))
    write_layer_sweep_package(summary, output_dir)

    valid_report = validate_layer_sweep_package(output_dir)
    assert valid_report["valid"] is True

    markdown_path = output_dir / "summary.md"
    markdown_path.write_text(markdown_path.read_text() + "\nprompt_text production ready\n")
    invalid_report = validate_layer_sweep_package(output_dir)

    assert invalid_report["valid"] is False
    assert "prohibited_raw_or_claim_text_present" in invalid_report["errors"]


def test_layer_sweep_cli_writes_and_validates_package(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    output_dir = tmp_path / "layer_sweep"
    report_args: list[str] = []
    for path in sample_report_paths(tmp_path):
        report_args.extend(["--report", str(path)])

    main(["--repo-root", str(Path.cwd()), *report_args, "--output-dir", str(output_dir)])
    validate_main(["--report-dir", str(output_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "summary.md").exists()
