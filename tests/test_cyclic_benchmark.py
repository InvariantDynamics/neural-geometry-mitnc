from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.cyclic_benchmark import (
    DEFAULT_PROMPT_SET_IDS,
    build_cyclic_benchmark_execution_plan,
    main,
    prompt_set_role,
    write_execution_plan,
)


FIXTURE_ROOT = Path(__file__).parents[1] / "protocols" / "benchmark_contracts"
RUN_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_run_manifest_v0.json"
SPLIT_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_split_manifest_v0.json"
GATE_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_gate_report_v0.json"
REPORT_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_benchmark_report_package_v0.json"


def test_prompt_set_role_marks_positives_and_controls() -> None:
    assert prompt_set_role("weekdays_v0") == "positive_control"
    assert prompt_set_role("months_v0") == "positive_control"
    assert prompt_set_role("clock_hours_v0") == "positive_control"
    assert prompt_set_role("compass_octants_v0") == "positive_control"
    assert prompt_set_role("compass_octants_fullword_v0") == "positive_control"
    assert prompt_set_role("chromatic_notes_v0") == "positive_control"
    assert prompt_set_role("chromatic_notes_symbolic_v0") == "positive_control"
    assert prompt_set_role("diatonic_notes_v0") == "positive_control"
    assert prompt_set_role("mod10_addition_v0") == "positive_control"
    assert prompt_set_role("mod10_residues_v0") == "positive_control"
    assert prompt_set_role("months_offset_addition_v0") == "positive_control"
    assert prompt_set_role("letters_multitemplate_v0") == "negative_control"
    assert prompt_set_role("weekdays_shuffled_labels_v0") == "negative_control"
    assert prompt_set_role("weekdays_identity_control_v0") == "negative_control"
    assert prompt_set_role("weekdays_line_order_control_v0") == "negative_control"
    assert prompt_set_role("months_identity_control_v0") == "negative_control"
    assert prompt_set_role("months_line_order_control_v0") == "negative_control"
    assert prompt_set_role("clock_hours_shuffled_labels_v0") == "negative_control"
    assert prompt_set_role("compass_octants_fullword_shuffled_labels_v0") == "negative_control"
    assert prompt_set_role("chromatic_notes_symbolic_shuffled_labels_v0") == "negative_control"
    assert prompt_set_role("diatonic_notes_shuffled_labels_v0") == "negative_control"
    assert prompt_set_role("mod10_addition_shuffled_labels_v0") == "negative_control"
    assert prompt_set_role("months_offset_addition_shuffled_labels_v0") == "negative_control"


def test_ablation_prompt_sets_are_not_in_default_benchmark_surface() -> None:
    assert "compass_octants_fullword_v0" not in DEFAULT_PROMPT_SET_IDS
    assert "chromatic_notes_symbolic_v0" not in DEFAULT_PROMPT_SET_IDS
    assert "diatonic_notes_v0" not in DEFAULT_PROMPT_SET_IDS
    assert "mod10_addition_v0" not in DEFAULT_PROMPT_SET_IDS
    assert "months_offset_addition_v0" not in DEFAULT_PROMPT_SET_IDS


def test_build_cyclic_benchmark_execution_plan_is_contract_aligned(tmp_path: Path) -> None:
    output_dir = tmp_path / "lab" / "benchmark"
    plan = build_cyclic_benchmark_execution_plan(
        repo_root=Path.cwd(),
        run_manifest_path=RUN_FIXTURE,
        split_manifest_path=SPLIT_FIXTURE,
        gate_report_path=GATE_FIXTURE,
        report_package_path=REPORT_FIXTURE,
        output_dir=output_dir,
    )

    assert plan["schema_version"] == "sno.cyclic_benchmark_execution_plan.v0"
    assert plan["benchmark_id"] == "cyclic_weekday_month_local_benchmark_v0"
    assert plan["claim_classification"] == "execution_plan_not_benchmark_evidence"
    assert plan["model_ref"]["model_key"] == "pythia410m"
    assert plan["frame_policy"]["layer_indices"] == [12, 24]
    assert set(plan["split_roles"]) == {"METRIC_TRAINING", "CALIBRATION", "PRIMARY_EVALUATION", "REPLICATION"}
    assert len(plan["gate_ids"]) == 7
    assert [item["prompt_set_id"] for item in plan["prompt_sets"]] == DEFAULT_PROMPT_SET_IDS
    assert all(item["prompt_text_persisted"] is False for item in plan["prompt_sets"])
    assert plan["artifact_policy"]["raw_payloads_in_git"] is False
    assert "activations/final_token_layers_12_24.safetensors" in plan["artifact_policy"]["expected_payload_files"]
    assert plan["valid"] is True


def test_write_execution_plan_writes_json_outside_repo(tmp_path: Path) -> None:
    output_dir = tmp_path / "lab" / "benchmark"
    plan = build_cyclic_benchmark_execution_plan(
        repo_root=Path.cwd(),
        run_manifest_path=RUN_FIXTURE,
        split_manifest_path=SPLIT_FIXTURE,
        gate_report_path=GATE_FIXTURE,
        report_package_path=REPORT_FIXTURE,
        output_dir=output_dir,
    )

    path = write_execution_plan(plan, output_dir)

    assert path == output_dir / "cyclic_benchmark_execution_plan.json"
    payload = json.loads(path.read_text())
    assert payload["model_ref"]["model_key"] == "pythia410m"


def test_cyclic_benchmark_plan_refuses_repo_output_dir() -> None:
    with pytest.raises(RuntimeError, match="inside repo"):
        build_cyclic_benchmark_execution_plan(
            repo_root=Path.cwd(),
            run_manifest_path=RUN_FIXTURE,
            split_manifest_path=SPLIT_FIXTURE,
            gate_report_path=GATE_FIXTURE,
            report_package_path=REPORT_FIXTURE,
            output_dir=Path.cwd() / "generated",
        )


def test_cyclic_benchmark_plan_rejects_insufficient_controls(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="negative-control"):
        build_cyclic_benchmark_execution_plan(
            repo_root=Path.cwd(),
            run_manifest_path=RUN_FIXTURE,
            split_manifest_path=SPLIT_FIXTURE,
            gate_report_path=GATE_FIXTURE,
            report_package_path=REPORT_FIXTURE,
            output_dir=tmp_path / "lab" / "benchmark",
            prompt_set_ids=["weekdays_v0", "months_v0"],
        )


def test_cyclic_benchmark_plan_cli_writes_plan(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    output_dir = tmp_path / "lab" / "benchmark"
    main(
        [
            "--repo-root",
            str(Path.cwd()),
            "--run-manifest",
            str(RUN_FIXTURE),
            "--split-manifest",
            str(SPLIT_FIXTURE),
            "--gate-report",
            str(GATE_FIXTURE),
            "--report-package",
            str(REPORT_FIXTURE),
            "--output-dir",
            str(output_dir),
        ]
    )

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (output_dir / "cyclic_benchmark_execution_plan.json").exists()
