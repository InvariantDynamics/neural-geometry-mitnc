from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_behavior_diagnostics import (
    build_behavior_diagnostics,
    expected_arithmetic_result,
    expected_surface_successor,
    main,
    normalize_surface,
)
from neural_geometry.prompt_sets import load_prompt_set


def behavior_execution_plan() -> dict[str, Any]:
    return {
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "model_ref": {"model_key": "pythia410m"},
        "frame_policy": {"token_position": "final_token"},
        "prompt_sets": [
            {
                "prompt_set_id": "weekdays_v0",
                "role": "positive_control",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "compass_octants_fullword_v0",
                "role": "positive_control",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "weekdays_shuffled_labels_v0",
                "role": "negative_control",
                "ground_truth_topology": "S1_SHUFFLED_CONTROL",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "mod10_addition_v0",
                "role": "positive_control",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "months_offset_addition_v0",
                "role": "positive_control",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
        ],
    }


def row(prompt_set_id: str, prompt_id: str, token_texts: list[str]) -> dict[str, Any]:
    return {
        "schema_version": "sno.cyclic_benchmark_behavior_row.v0",
        "prompt_set_id": prompt_set_id,
        "prompt_id": prompt_id,
        "prompt_text_persisted": False,
        "top_tokens": [
            {"token_id": index, "token_text": token_text, "probability": 1.0 / (index + 2)}
            for index, token_text in enumerate(token_texts)
        ],
    }


def test_expected_surface_successor_uses_last_label_mention_not_declared_index() -> None:
    weekdays = load_prompt_set(Path.cwd(), "weekdays_v0")
    shuffled = load_prompt_set(Path.cwd(), "weekdays_shuffled_labels_v0")
    compass = load_prompt_set(Path.cwd(), "compass_octants_fullword_v0")

    assert expected_surface_successor(weekdays, 0) == "Wednesday"
    assert expected_surface_successor(shuffled, 0) == "Wednesday"
    assert expected_surface_successor(compass, 0) == "northeast"


def test_expected_arithmetic_result_uses_operation_metadata() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "mod10_addition_v0")
    months = load_prompt_set(Path.cwd(), "months_offset_addition_v0")

    assert expected_arithmetic_result(prompt_set, 0) == "0"
    assert expected_arithmetic_result(prompt_set, 7) == "7"
    assert expected_arithmetic_result(months, 1) == "February"


def test_build_behavior_diagnostics_reports_topk_without_prompt_text() -> None:
    weekdays = load_prompt_set(Path.cwd(), "weekdays_v0")
    compass = load_prompt_set(Path.cwd(), "compass_octants_fullword_v0")
    behavior_rows = [
        row("weekdays_v0", weekdays.prompt_ids[0], [" Tuesday", " Wednesday", " Friday"]),
        row("weekdays_v0", weekdays.prompt_ids[1], [" Friday", " Saturday", " Thursday"]),
        row("compass_octants_fullword_v0", compass.prompt_ids[0], [" northeast", " east"]),
    ]

    report = build_behavior_diagnostics(
        execution_plan=behavior_execution_plan(), behavior_rows=behavior_rows, repo_root=Path.cwd()
    )
    families = {family["prompt_set_id"]: family for family in report["families"]}

    assert report["schema_version"] == "sno.cyclic_behavior_diagnostics.v0"
    assert report["claim_classification"] == "diagnostic_not_benchmark_claim"
    assert families["weekdays_v0"]["evaluated_prompt_count"] == 2
    assert families["weekdays_v0"]["top1_hit_count"] == 0
    assert families["weekdays_v0"]["top3_hit_count"] == 2
    assert families["compass_octants_fullword_v0"]["top1_hit_count"] == 1
    assert families["weekdays_shuffled_labels_v0"]["missing_behavior_row_count"] == 7

    serialized = json.dumps(report, sort_keys=True)
    assert "Monday comes before" not in serialized
    assert "cosine_distance_matrix" not in serialized
    assert "top_tokens" not in serialized


def test_build_behavior_diagnostics_scores_modular_addition_results() -> None:
    arithmetic = load_prompt_set(Path.cwd(), "mod10_addition_v0")
    behavior_rows = [
        row("mod10_addition_v0", arithmetic.prompt_ids[0], [" 1", " 0"]),
        row("mod10_addition_v0", arithmetic.prompt_ids[7], [" 7", " 8"]),
    ]

    report = build_behavior_diagnostics(
        execution_plan=behavior_execution_plan(), behavior_rows=behavior_rows, repo_root=Path.cwd()
    )
    families = {family["prompt_set_id"]: family for family in report["families"]}

    assert families["mod10_addition_v0"]["operation_type"] == "modular_addition"
    assert families["mod10_addition_v0"]["operation_modulus"] == 10
    assert families["mod10_addition_v0"]["evaluated_prompt_count"] == 2
    assert families["mod10_addition_v0"]["top1_hit_count"] == 1
    assert families["mod10_addition_v0"]["top3_hit_count"] == 2


def test_build_behavior_diagnostics_scores_cyclic_offset_results() -> None:
    months = load_prompt_set(Path.cwd(), "months_offset_addition_v0")
    behavior_rows = [
        row("months_offset_addition_v0", months.prompt_ids[1], [" March", " February"]),
        row("months_offset_addition_v0", months.prompt_ids[11], [" December", " November"]),
    ]

    report = build_behavior_diagnostics(
        execution_plan=behavior_execution_plan(), behavior_rows=behavior_rows, repo_root=Path.cwd()
    )
    families = {family["prompt_set_id"]: family for family in report["families"]}

    assert families["months_offset_addition_v0"]["operation_type"] == "cyclic_offset_addition"
    assert families["months_offset_addition_v0"]["operation_modulus"] == 12
    assert families["months_offset_addition_v0"]["evaluated_prompt_count"] == 2
    assert families["months_offset_addition_v0"]["top1_hit_count"] == 1
    assert families["months_offset_addition_v0"]["top3_hit_count"] == 2


def test_normalize_surface_strips_token_boundaries() -> None:
    assert normalize_surface(" Tuesday, ") == "tuesday"
    assert normalize_surface(" C#") == "c#"


def test_cyclic_behavior_diagnostics_cli_writes_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    weekdays = load_prompt_set(Path.cwd(), "weekdays_v0")
    execution_plan_path = tmp_path / "execution_plan.json"
    behavior_path = tmp_path / "behavior.jsonl"
    output_path = tmp_path / "diagnostics" / "cyclic_behavior_diagnostics.json"
    execution_plan_path.write_text(json.dumps(behavior_execution_plan(), indent=2, sort_keys=True) + "\n")
    behavior_path.write_text(json.dumps(row("weekdays_v0", weekdays.prompt_ids[0], [" Wednesday"])) + "\n")

    main(
        [
            "--repo-root",
            str(Path.cwd()),
            "--execution-plan",
            str(execution_plan_path),
            "--behavior",
            str(behavior_path),
            "--output",
            str(output_path),
        ]
    )

    cli_output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in cli_output
    assert payload["family_count"] == 5
