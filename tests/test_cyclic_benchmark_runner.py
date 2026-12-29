from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from neural_geometry import cyclic_benchmark_runner as runner
from neural_geometry.cyclic_benchmark_runner import (
    activation_tensors_for_prompt_set,
    behavior_rows_from_logits,
    build_parser,
    maybe_log_cyclic_wandb,
    metric_bundle_payload,
    move_batch_to_device,
    run_cyclic_benchmark_payload,
    safe_key,
    select_torch_device,
    write_payload_artifacts,
)
from neural_geometry.prompt_sets import load_prompt_set
from neural_geometry.smoke_gpt2 import LabPaths


def test_safe_key_replaces_unsafe_characters() -> None:
    assert safe_key("prompt/set.v0") == "prompt_set_v0"


def test_select_torch_device_respects_cpu_request() -> None:
    assert select_torch_device("cpu") == "cpu"


def test_select_torch_device_rejects_unknown_device() -> None:
    try:
        select_torch_device("cuda")
    except ValueError as error:
        assert "unsupported device" in str(error)
    else:  # pragma: no cover - defensive failure path
        raise AssertionError("expected unsupported device to raise ValueError")


def test_run_cyclic_benchmark_payload_passes_explicit_prompt_sets_before_model_load(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, list[str] | None] = {}

    def fake_build_cyclic_benchmark_execution_plan(**kwargs):
        captured["prompt_set_ids"] = kwargs["prompt_set_ids"]
        return {
            "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
            "run_manifest_id": "cyclic_weekday_month_run_manifest_v0",
            "model_ref": {
                "model_id": "EleutherAI/pythia-410m-deduped",
                "model_revision": "test-revision",
            },
            "frame_policy": {"layer_indices": [12, 24], "token_position": "final_token"},
            "prompt_sets": [],
        }

    monkeypatch.setattr(runner, "build_cyclic_benchmark_execution_plan", fake_build_cyclic_benchmark_execution_plan)
    monkeypatch.setattr(runner, "write_execution_plan", lambda _plan, output_dir: output_dir / "plan.json")
    monkeypatch.setattr(runner, "model_cache_snapshot_path", lambda *_args: tmp_path / "missing_snapshot")

    args = build_parser().parse_args(
        [
            "--repo-root",
            str(Path.cwd()),
            "--run-manifest",
            str(tmp_path / "run_manifest.json"),
            "--split-manifest",
            str(tmp_path / "split_manifest.json"),
            "--gate-report",
            str(tmp_path / "gate_report.json"),
            "--report-package",
            str(tmp_path / "report_package.json"),
            "--output-dir",
            str(tmp_path / "payload"),
            "--hf-hub-cache",
            str(tmp_path / "hf_cache"),
            "--prompt-set",
            "compass_octants_fullword_v0",
            "--prompt-set",
            "compass_octants_fullword_shuffled_labels_v0",
        ]
    )

    try:
        run_cyclic_benchmark_payload(args)
    except RuntimeError as error:
        assert "expected downloaded model snapshot" in str(error)
    else:  # pragma: no cover - defensive failure path
        raise AssertionError("expected missing local model snapshot to stop before model inference")

    assert captured["prompt_set_ids"] == [
        "compass_octants_fullword_v0",
        "compass_octants_fullword_shuffled_labels_v0",
    ]


def test_move_batch_to_device_moves_all_tensors() -> None:
    batch = {"input_ids": torch.ones((2, 3), dtype=torch.long), "attention_mask": torch.ones((2, 3), dtype=torch.long)}
    moved = move_batch_to_device(batch, "cpu")

    assert set(moved) == {"input_ids", "attention_mask"}
    assert all(tensor.device.type == "cpu" for tensor in moved.values())


def test_maybe_log_cyclic_wandb_disabled_records_safe_status(tmp_path: Path) -> None:
    paths = LabPaths(
        lab_root=tmp_path / "lab",
        hf_hub_cache=tmp_path / "lab" / "cache" / "huggingface" / "hub",
        run_root=tmp_path / "lab" / "runs",
        wandb_dir=tmp_path / "lab" / "cache" / "wandb",
        wandb_mode="disabled",
        wandb_entity="invariant-dynamics",
        wandb_project="neural-geometry",
    )
    plan = {
        "model_ref": {"model_id": "EleutherAI/pythia-410m-deduped", "model_revision": "revision", "model_key": "pythia410m"},
        "frame_policy": {"layer_indices": [12, 24], "token_position": "final_token"},
    }
    summary = {
        "run_id": "cyclic_payload_test",
        "claim_classification": "payload_run_not_benchmark_evidence_until_gated",
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "run_manifest_id": "cyclic_weekday_month_run_manifest_v0",
        "requested_device": "auto",
        "device": "cpu",
        "prompt_set_count": 1,
        "activation_tensor_count": 2,
        "behavior_row_count": 7,
        "artifacts": {
            "activation": {"sha256": "a" * 64},
            "behavior": {"sha256": "b" * 64},
            "metric_bundle": {"sha256": "c" * 64},
        },
    }

    status = maybe_log_cyclic_wandb(paths, plan, summary)

    assert status["status"] == "not_attempted"
    assert status["raw_activations_logged"] is False
    assert status["raw_logits_logged"] is False
    assert status["prompts_logged"] is False


def test_activation_tensors_for_prompt_set_includes_source_and_distance_units() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "letters_multitemplate_v0")
    hidden_states = (torch.arange(48 * 2 * 4, dtype=torch.float32).reshape(48, 2, 4),)
    attention_mask = torch.ones((48, 2), dtype=torch.long)

    tensors = activation_tensors_for_prompt_set(
        prompt_set=prompt_set,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        layer_indices=[0],
    )

    assert tensors["letters_multitemplate_v0__layer_0__source_final_token"].shape == (48, 4)
    assert tensors["letters_multitemplate_v0__layer_0__distance_unit_final_token"].shape == (12, 4)


def test_activation_tensors_for_prompt_set_do_not_share_saved_storage() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "weekdays_v0")
    hidden_states = (torch.arange(7 * 2 * 4, dtype=torch.float32).reshape(7, 2, 4),)
    attention_mask = torch.ones((7, 2), dtype=torch.long)

    tensors = activation_tensors_for_prompt_set(
        prompt_set=prompt_set,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        layer_indices=[0],
    )
    source = tensors["weekdays_v0__layer_0__source_final_token"]
    distance_units = tensors["weekdays_v0__layer_0__distance_unit_final_token"]

    assert torch.equal(source, distance_units)
    assert source.data_ptr() != distance_units.data_ptr()


def test_behavior_rows_from_logits_records_top_tokens_without_prompt_text() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "weekdays_v0")
    logits = torch.zeros((7, 2, 5), dtype=torch.float32)
    logits[:, 1, 3] = 10.0
    attention_mask = torch.ones((7, 2), dtype=torch.long)

    rows = behavior_rows_from_logits(
        prompt_set=prompt_set,
        logits=logits,
        attention_mask=attention_mask,
        decode_token=lambda token_id: f"token-{token_id}",
        top_k=2,
    )

    assert len(rows) == 7
    assert rows[0]["prompt_text_persisted"] is False
    assert rows[0]["top_tokens"][0]["token_id"] == 3
    assert rows[0]["top_tokens"][0]["token_text"] == "token-3"
    assert "prompt_text" not in rows[0]


def test_write_payload_artifacts_writes_safetensors_jsonl_and_metric_bundle(tmp_path: Path) -> None:
    activation_tensors = {"weekdays_v0__layer_12__source_final_token": torch.ones((2, 3), dtype=torch.float32)}
    behavior_rows = [
        {
            "schema_version": "sno.cyclic_benchmark_behavior_row.v0",
            "prompt_set_id": "weekdays_v0",
            "prompt_id": "weekday_monday_v0",
            "prompt_text_persisted": False,
            "top_tokens": [{"token_id": 1, "token_text": " Monday", "probability": 0.9}],
        }
    ]
    metric_bundle = metric_bundle_payload(
        benchmark_id="cyclic_weekday_month_local_benchmark_v0",
        model_ref={"model_key": "pythia410m", "model_id": "EleutherAI/pythia-410m-deduped"},
        frame_policy={"layer_indices": [12, 24], "token_position": "final_token"},
        distance_summaries_by_prompt_set={"weekdays_v0": []},
    )

    artifacts = write_payload_artifacts(
        output_dir=tmp_path,
        frame_policy={"layer_indices": [12, 24], "token_position": "final_token"},
        activation_tensors=activation_tensors,
        behavior_rows=behavior_rows,
        metric_bundle=metric_bundle,
    )

    activation_path = Path(artifacts["activation"]["path"])
    behavior_path = Path(artifacts["behavior"]["path"])
    metric_path = Path(artifacts["metric_bundle"]["path"])
    assert load_file(activation_path)["weekdays_v0__layer_12__source_final_token"].shape == (2, 3)
    assert json.loads(behavior_path.read_text().splitlines()[0])["prompt_text_persisted"] is False
    assert json.loads(metric_path.read_text())["schema_version"] == "sno.cyclic_benchmark_metric_bundle_payload.v0"
    assert len(artifacts["activation"]["sha256"]) == 64


def test_write_payload_artifacts_names_files_from_frame_policy(tmp_path: Path) -> None:
    artifacts = write_payload_artifacts(
        output_dir=tmp_path,
        frame_policy={"layer_indices": [8, 16], "token_position": "final_token"},
        activation_tensors={"weekdays_v0__layer_8__source_final_token": torch.ones((2, 3), dtype=torch.float32)},
        behavior_rows=[],
        metric_bundle={"schema_version": "sno.cyclic_benchmark_metric_bundle_payload.v0"},
    )

    assert artifacts["activation"]["path"].endswith("activations/final_token_layers_8_16.safetensors")
    assert artifacts["behavior"]["path"].endswith("behavior/final_token_layers_8_16.jsonl")
