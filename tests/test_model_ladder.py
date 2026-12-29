from __future__ import annotations

from pathlib import Path

from neural_geometry.model_ladder import (
    build_model_execution_plan,
    build_model_ladder_plan,
    execution_main,
    validate_model_execution_plan,
    validate_model_ladder_plan,
)
from neural_geometry.smoke_gpt2 import model_cache_snapshot_path


def test_model_ladder_marks_cached_compatible_model_ready(tmp_path: Path) -> None:
    snapshot = model_cache_snapshot_path(
        tmp_path,
        "EleutherAI/pythia-410m-deduped",
        "c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
    )
    snapshot.mkdir(parents=True)

    plan = build_model_ladder_plan(
        repo_root=Path.cwd(),
        model_keys=["pythia410m"],
        hf_hub_cache=tmp_path,
    )

    validation = validate_model_ladder_plan(plan)
    assert validation["valid"] is True
    assert plan["models"][0]["readiness"] == "ready_for_local_payload"
    assert plan["models"][0]["current_cyclic_runner_compatible"] is True
    assert plan["models"][0]["local_cache"]["snapshot_present"] is True


def test_model_ladder_marks_missing_pythia_cache_as_download_ready(tmp_path: Path) -> None:
    plan = build_model_ladder_plan(
        repo_root=Path.cwd(),
        model_keys=["pythia1b"],
        hf_hub_cache=tmp_path,
    )

    assert plan["models"][0]["readiness"] == "ready_after_cache_download"
    assert plan["models"][0]["default_layer_indices"] == [8, 16]
    assert plan["next_execution_candidates"][0]["model_key"] == "pythia1b"


def test_model_ladder_keeps_llama4_scout_plan_only(tmp_path: Path) -> None:
    plan = build_model_ladder_plan(
        repo_root=Path.cwd(),
        model_keys=["llama4_scout_17b_16e_instruct"],
        hf_hub_cache=tmp_path,
    )

    entry = plan["models"][0]
    assert entry["readiness"] == "plan_only_runner_gap"
    assert entry["requires_auth"] is True
    assert entry["interface"] == "image_text_to_text"
    assert entry["current_cyclic_runner_compatible"] is False
    assert plan["next_execution_candidates"] == []


def test_model_execution_plan_for_missing_pythia_includes_download_and_smoke_commands(tmp_path: Path) -> None:
    execution_root = tmp_path / "execution"

    plan = build_model_execution_plan(
        repo_root=Path.cwd(),
        model_key="pythia1b",
        hf_hub_cache=tmp_path / "hf-cache",
        execution_root=execution_root,
    )

    validation = validate_model_execution_plan(plan)
    command_text = "\n".join(plan["commands"])
    assert validation["valid"] is True
    assert plan["readiness"] == "ready_after_cache_download"
    assert plan["default_layer_indices"] == [8, 16]
    assert plan["snapshot_present"] is False
    assert plan["runner_compatible"] is True
    assert command_text.startswith("hf download EleutherAI/pythia-1b-deduped")
    assert "uv run ng-smoke-gpt2 --model-key pythia1b --prompt-set weekdays_v0 --structure-report" in command_text
    assert f"uv run ng-build-smoke-suite-spec --repo-root . --model-key pythia1b --output {execution_root}" in command_text
    assert "prompt_text" not in command_text
    assert "logits" not in command_text


def test_model_execution_plan_for_cached_pythia_skips_download(tmp_path: Path) -> None:
    cache = tmp_path / "hf-cache"
    snapshot = model_cache_snapshot_path(
        cache,
        "EleutherAI/pythia-410m-deduped",
        "c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
    )
    snapshot.mkdir(parents=True)

    plan = build_model_execution_plan(
        repo_root=Path.cwd(),
        model_key="pythia410m",
        hf_hub_cache=cache,
        execution_root=tmp_path / "execution",
    )

    assert plan["readiness"] == "ready_for_local_payload"
    assert plan["commands"][0].startswith("uv run ng-smoke-gpt2")
    assert all(not command.startswith("hf download") for command in plan["commands"])


def test_model_execution_plan_marks_llama4_scout_without_commands(tmp_path: Path) -> None:
    plan = build_model_execution_plan(
        repo_root=Path.cwd(),
        model_key="llama4_scout_17b_16e_instruct",
        hf_hub_cache=tmp_path / "hf-cache",
        execution_root=tmp_path / "execution",
    )

    validation = validate_model_execution_plan(plan)
    assert validation["valid"] is True
    assert plan["readiness"] == "plan_only_runner_gap"
    assert plan["runner_compatible"] is False
    assert plan["commands"] == []
    assert plan["blocking_reasons"]


def test_model_execution_plan_cli_writes_plan(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "pythia1b_execution_plan.json"

    execution_main(
        [
            "--repo-root",
            str(Path.cwd()),
            "--model-key",
            "pythia1b",
            "--hf-hub-cache",
            str(tmp_path / "hf-cache"),
            "--execution-root",
            str(tmp_path / "execution"),
            "--output",
            str(output),
        ]
    )

    assert output.exists()
    assert '"schema_version": "sno.model_execution_plan_validation.v0"' in capsys.readouterr().out
