from __future__ import annotations

import json
from pathlib import Path

from neural_geometry.llama_tomographic_ladder import (
    build_llama_l0_registry_preflight,
    build_llama_ladder_plan,
    l0_preflight_main,
    main,
    validate_l0_preflight_main,
    validate_llama_l0_registry_preflight,
    validate_llama_ladder_plan,
    validate_main,
)


def test_llama_ladder_plan_declares_plan_only_blockers_and_stages(tmp_path: Path) -> None:
    plan = build_llama_ladder_plan(repo_root=Path.cwd(), hf_hub_cache=tmp_path / "hf")
    serialized = json.dumps(plan, sort_keys=True).lower()

    assert plan["schema_version"] == "sno.llama_tomographic_ladder_plan.v0"
    assert plan["candidate_count"] >= 4
    assert all(candidate["revision_policy"] == "pin_exact_snapshot_revision_before_execution" for candidate in plan["candidates"])
    assert any(candidate["requires_auth"] is True for candidate in plan["candidates"])
    assert any(candidate["scientific_anchor"] is False for candidate in plan["candidates"])
    assert any(entry["model_key"] == "llama4_scout_17b_16e_instruct" for entry in plan["excluded_registry_entries"])
    assert {stage["stage_id"] for stage in plan["stages"]} >= {"L0_registry_cache_preflight", "L1_llama_runner_smoke", "L2_llama_z1_atlas"}
    assert "validated sno" not in serialized
    assert validate_llama_ladder_plan(plan)["valid"] is True


def test_llama_ladder_plan_reads_local_config_when_snapshot_exists(tmp_path: Path) -> None:
    snapshot = tmp_path / "hf" / "models--TinyLlama--TinyLlama-1.1B-Chat-v1.0" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 22}) + "\n")

    plan = build_llama_ladder_plan(repo_root=Path.cwd(), hf_hub_cache=tmp_path / "hf")
    tiny = next(candidate for candidate in plan["candidates"] if candidate["model_key"] == "tinyllama_1_1b_chat_v1")

    assert tiny["local_cache"]["snapshot_count"] == 1
    assert tiny["local_cache"]["config_summary"]["hidden_state_tensor_count"] == 23
    assert tiny["local_cache"]["config_summary"]["default_dense_layers"] == [0, 5, 11, 16, 22]


def test_llama_ladder_cli_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "llama_ladder.json"

    main(["--repo-root", str(Path.cwd()), "--hf-hub-cache", str(tmp_path / "hf"), "--output", str(output)])
    validate_main(["--plan", str(output)])

    stdout = capsys.readouterr().out
    payload = json.loads(output.read_text())
    assert '"valid": true' in stdout
    assert payload["candidate_count"] >= 4


def test_llama_l0_preflight_emits_registry_candidate_from_local_config(tmp_path: Path) -> None:
    revision = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"
    snapshot = tmp_path / "hf" / "models--TinyLlama--TinyLlama-1.1B-Chat-v1.0" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 22}) + "\n")

    preflight = build_llama_l0_registry_preflight(repo_root=Path.cwd(), hf_hub_cache=tmp_path / "hf")
    tiny = next(candidate for candidate in preflight["candidates"] if candidate["model_key"] == "tinyllama_1_1b_chat_v1")

    assert tiny["readiness"] == "registry_entry_ready"
    assert tiny["selected_revision"] == revision
    assert tiny["registry_entry_candidate"]["revision"] == revision
    assert tiny["registry_entry_candidate"]["hidden_state_tensor_count"] == 23
    assert tiny["registry_entry_candidate"]["default_layer_indices"] == [0, 5, 11, 16, 22]
    assert tiny["registry_entry_candidate"]["execution_tier"] == "architecture_portability_smoke"
    assert validate_llama_l0_registry_preflight(preflight)["valid"] is True


def test_llama_l0_preflight_blocks_gated_without_confirmation(tmp_path: Path) -> None:
    snapshot = tmp_path / "hf" / "models--meta-llama--Llama-3.2-1B" / "snapshots" / "llama-rev"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 16}) + "\n")

    preflight = build_llama_l0_registry_preflight(repo_root=Path.cwd(), hf_hub_cache=tmp_path / "hf")
    llama = next(candidate for candidate in preflight["candidates"] if candidate["model_key"] == "llama3_2_1b")

    assert llama["readiness"] == "blocked"
    assert "manual Hugging Face gated access confirmation not supplied" in llama["blocking_reasons"]


def test_llama_l0_preflight_cli_round_trip(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "llama_l0_preflight.json"

    l0_preflight_main(["--repo-root", str(Path.cwd()), "--hf-hub-cache", str(tmp_path / "hf"), "--output", str(output)])
    validate_l0_preflight_main(["--preflight", str(output)])

    stdout = capsys.readouterr().out
    payload = json.loads(output.read_text())
    assert '"valid": true' in stdout
    assert payload["schema_version"] == "sno.llama_l0_registry_preflight.v0"
