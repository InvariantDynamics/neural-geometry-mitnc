from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.pythia_family_comparison import (
    build_comparison,
    main,
    render_markdown,
    validate_comparison_package,
    validate_main,
    write_comparison_package,
)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def sample_structure_report(model_key: str, prompt_set_id: str, passed: bool, spearman: float) -> dict[str, object]:
    return {
        "schema_version": "sno.structure_recovery_report.v0",
        "evidence_class": "EXPLORATORY_STRUCTURE_RECOVERY_SMOKE",
        "run_id": f"run_{model_key}_{prompt_set_id}",
        "model_key": model_key,
        "model_id": "EleutherAI/pythia-1b-deduped",
        "model_revision": "revision-test",
        "prompt_set_id": prompt_set_id,
        "concept_family": prompt_set_id,
        "ground_truth_topology": "I",
        "structure_type": "line",
        "layer_indices": [8, 16],
        "prompt_text_persisted": False,
        "exploratory_gate_passed": passed,
        "best_metric": {
            "layer_index": 8,
            "metric": "euclidean_distance",
            "observed_spearman": spearman,
            "permutation_percentile": 1.0 if passed else 0.4,
            "p_upper": 0.001 if passed else 0.6,
            "passed_exploratory_gate": passed,
        },
    }


def sample_index() -> dict[str, object]:
    model_key = "pythia1b"
    prompt_results = {
        "weekdays_v0": (True, 0.67),
        "months_v0": (True, 0.57),
        "letters_multitemplate_v0": (True, 0.62),
        "weekdays_shuffled_labels_v0": (False, -0.16),
        "months_shuffled_labels_v0": (False, 0.03),
        "letters_multitemplate_shuffled_labels_v0": (False, -0.01),
    }
    return {
        "schema_version": "sno.local_lab_index.v0",
        "claim_classification": "metadata_index_not_benchmark_claim",
        "models": [
            {
                "model_key": model_key,
                "model_id": "EleutherAI/pythia-1b-deduped",
                "revision": "revision-test",
                "family": "gpt_neox",
                "default_layer_indices": [8, 16],
                "hidden_state_tensor_count": 17,
                "hf_snapshot_exists": True,
            }
        ],
        "structure_recovery_reports": [
            sample_structure_report(model_key, prompt_set_id, passed, spearman)
            for prompt_set_id, (passed, spearman) in prompt_results.items()
        ],
        "smoke_suite_summaries": [
            {
                "schema_version": "sno.smoke_suite_summary.v0",
                "suite_id": "letters_multitemplate_pythia1b_v0_local",
                "passed": True,
                "pair_count": 1,
                "model_keys": [model_key],
            }
        ],
    }


def test_build_comparison_summarizes_expected_split_without_raw_payloads() -> None:
    comparison = build_comparison(sample_index(), model_keys=["pythia1b"])
    markdown = render_markdown(comparison)
    model_summary = comparison["model_summaries"][0]

    assert comparison["claim_classification"] == "pythia_family_smoke_comparison_not_benchmark_claim"
    assert comparison["raw_payload_content_rendered"] is False
    assert comparison["family_pattern_passed"] is True
    assert model_summary["positive_pass_count"] == 3
    assert model_summary["control_fail_count"] == 3
    assert model_summary["expected_split_pattern_passed"] is True
    assert "weekdays_v0" in markdown
    assert "prompt_text" not in markdown
    assert "top_tokens" not in markdown


def test_comparison_package_validation_rejects_claim_or_payload_markers(tmp_path: Path) -> None:
    comparison = build_comparison(sample_index(), model_keys=["pythia1b"])
    output_dir = tmp_path / "comparison"
    write_comparison_package(comparison, output_dir)

    valid_report = validate_comparison_package(output_dir)
    assert valid_report["valid"] is True

    markdown_path = output_dir / "comparison.md"
    markdown_path.write_text(markdown_path.read_text() + "\nprompt_text production ready\n")
    invalid_report = validate_comparison_package(output_dir)

    assert invalid_report["valid"] is False
    assert "prohibited_raw_or_claim_text_present" in invalid_report["errors"]


def test_comparison_cli_writes_and_validates_package(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    index_path = tmp_path / "lab_index.json"
    output_dir = tmp_path / "comparison"
    write_json(index_path, sample_index())

    main([
        "--repo-root",
        str(Path.cwd()),
        "--index",
        str(index_path),
        "--model-key",
        "pythia1b",
        "--output-dir",
        str(output_dir),
    ])
    validate_main(["--report-dir", str(output_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (output_dir / "comparison.json").exists()
    assert (output_dir / "comparison.md").exists()
