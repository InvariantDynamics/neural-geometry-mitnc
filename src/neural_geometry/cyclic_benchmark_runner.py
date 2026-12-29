from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from neural_geometry.cyclic_benchmark import build_cyclic_benchmark_execution_plan, payload_file_stem, write_execution_plan
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.smoke_gpt2 import (
    assert_path_outside_repo,
    default_lab_paths,
    distance_unit_metadata,
    ensure_lab_dirs,
    LabPaths,
    model_cache_snapshot_path,
    select_final_non_padding_token,
    sha256_file,
    summarize_pairwise_distances,
    utc_timestamp,
)

PAYLOAD_RUN_SUMMARY_SCHEMA_VERSION = "sno.cyclic_benchmark_payload_run_summary.v0"
METRIC_BUNDLE_PAYLOAD_SCHEMA_VERSION = "sno.cyclic_benchmark_metric_bundle_payload.v0"
ALLOWED_DEVICES = {"auto", "cpu", "mps"}


def safe_key(text: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in text)


def stable_payload_run_id(*, benchmark_id: str, run_manifest_id: str, model_id: str, revision: str, created_at: str) -> str:
    digest = hashlib.sha256(
        f"{benchmark_id}|{run_manifest_id}|{model_id}|{revision}|{created_at}".encode("utf-8")
    ).hexdigest()[:16]
    return f"cyclic_payload_{digest}"


def select_torch_device(requested_device: str) -> str:
    if requested_device not in ALLOWED_DEVICES:
        allowed = ", ".join(sorted(ALLOWED_DEVICES))
        raise ValueError(f"unsupported device {requested_device!r}; expected one of: {allowed}")
    if requested_device == "cpu":
        return "cpu"
    if requested_device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("requested MPS device but torch.backends.mps.is_available() is false")
        return "mps"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def move_batch_to_device(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def activation_tensors_for_prompt_set(
    *,
    prompt_set: PromptSet,
    hidden_states: tuple[torch.Tensor, ...],
    attention_mask: torch.Tensor,
    layer_indices: list[int],
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    units = distance_unit_metadata(prompt_set)
    for layer_index in layer_indices:
        if layer_index >= len(hidden_states):
            raise ValueError(f"layer index {layer_index} out of range for {len(hidden_states)} hidden-state tensors")
        final_tokens = select_final_non_padding_token(hidden_states[layer_index], attention_mask).detach().float().cpu().contiguous()
        tensors[f"{safe_key(prompt_set.prompt_set_id)}__layer_{layer_index}__source_final_token"] = final_tokens.clone().contiguous()
        if units.aggregation:
            from neural_geometry.smoke_gpt2 import aggregate_prompt_vectors

            distance_units = aggregate_prompt_vectors(final_tokens, prompt_set).detach().float().cpu().contiguous()
        else:
            distance_units = final_tokens.clone().contiguous()
        tensors[f"{safe_key(prompt_set.prompt_set_id)}__layer_{layer_index}__distance_unit_final_token"] = distance_units.clone().contiguous()
    return tensors


def behavior_rows_from_logits(
    *,
    prompt_set: PromptSet,
    logits: torch.Tensor,
    attention_mask: torch.Tensor,
    decode_token: Callable[[int], str],
    top_k: int,
) -> list[dict[str, Any]]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    token_indices = attention_mask.sum(dim=1).to(dtype=torch.long) - 1
    batch_indices = torch.arange(logits.shape[0], device=logits.device)
    final_logits = logits[batch_indices, token_indices, :].detach().float().cpu()
    probabilities = torch.softmax(final_logits, dim=-1)
    values, indices = torch.topk(probabilities, k=min(top_k, probabilities.shape[-1]), dim=-1)
    rows: list[dict[str, Any]] = []
    for row_index, prompt_id in enumerate(prompt_set.prompt_ids):
        rows.append(
            {
                "schema_version": "sno.cyclic_benchmark_behavior_row.v0",
                "prompt_set_id": prompt_set.prompt_set_id,
                "prompt_id": prompt_id,
                "prompt_text_persisted": False,
                "top_tokens": [
                    {
                        "token_id": int(token_id),
                        "token_text": decode_token(int(token_id)),
                        "probability": round(float(probability), 10),
                    }
                    for token_id, probability in zip(indices[row_index].tolist(), values[row_index].tolist(), strict=True)
                ],
            }
        )
    return rows


def metric_bundle_payload(
    *,
    benchmark_id: str,
    model_ref: dict[str, Any],
    frame_policy: dict[str, Any],
    distance_summaries_by_prompt_set: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    return {
        "schema_version": METRIC_BUNDLE_PAYLOAD_SCHEMA_VERSION,
        "benchmark_id": benchmark_id,
        "model_ref": model_ref,
        "frame_policy": frame_policy,
        "metric_families": [
            "projection_shadow",
            "structural_observability",
            "local_geometry_distortion",
            "observer_metric_error",
        ],
        "distance_summaries_by_prompt_set": distance_summaries_by_prompt_set,
        "limitations": [
            "benchmark payload artifact; store outside Git",
            "distance summaries are inputs to gate evaluation, not standalone H1/H2 evidence",
            "requires validated manifests and report package before use in claims",
        ],
    }


def write_payload_artifacts(
    *,
    output_dir: Path,
    frame_policy: dict[str, Any],
    activation_tensors: dict[str, torch.Tensor],
    behavior_rows: list[dict[str, Any]],
    metric_bundle: dict[str, Any],
) -> dict[str, dict[str, str]]:
    payload_stem = payload_file_stem(frame_policy)
    activation_path = output_dir / "activations" / f"{payload_stem}.safetensors"
    behavior_path = output_dir / "behavior" / f"{payload_stem}.jsonl"
    metric_path = output_dir / "metrics" / "metric_bundle.json"
    activation_path.parent.mkdir(parents=True, exist_ok=True)
    behavior_path.parent.mkdir(parents=True, exist_ok=True)
    metric_path.parent.mkdir(parents=True, exist_ok=True)

    save_file(activation_tensors, activation_path)
    behavior_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in behavior_rows))
    metric_path.write_text(json.dumps(metric_bundle, indent=2, sort_keys=True) + "\n")
    return {
        "activation": {"path": str(activation_path), "sha256": sha256_file(activation_path)},
        "behavior": {"path": str(behavior_path), "sha256": sha256_file(behavior_path)},
        "metric_bundle": {"path": str(metric_path), "sha256": sha256_file(metric_path)},
    }


def maybe_log_cyclic_wandb(paths: LabPaths, plan: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    telemetry_status: dict[str, Any] = {
        "mode": paths.wandb_mode,
        "entity": paths.wandb_entity,
        "project": paths.wandb_project,
        "dir": str(paths.wandb_dir),
        "attempted": paths.wandb_mode != "disabled",
        "status": "not_attempted" if paths.wandb_mode == "disabled" else "pending",
        "raw_activations_logged": False,
        "raw_logits_logged": False,
        "prompts_logged": False,
    }
    if paths.wandb_mode == "disabled":
        return telemetry_status
    try:
        import wandb
    except ImportError as error:
        telemetry_status["status"] = "unavailable"
        telemetry_status["error"] = error.__class__.__name__
        return telemetry_status

    artifact_checksums = summary["artifacts"]
    run: Any = None
    try:
        run = wandb.init(
            project=paths.wandb_project,
            entity=paths.wandb_entity,
            dir=str(paths.wandb_dir),
            mode=paths.wandb_mode,
            name=summary["run_id"],
            config={
                "evidence_class": summary["claim_classification"],
                "benchmark_id": summary["benchmark_id"],
                "run_manifest_id": summary["run_manifest_id"],
                "model_id": plan["model_ref"]["model_id"],
                "model_key": plan["model_ref"].get("model_key"),
                "model_revision": plan["model_ref"]["model_revision"],
                "layer_indices": plan["frame_policy"]["layer_indices"],
                "token_position": plan["frame_policy"]["token_position"],
                "requested_device": summary["requested_device"],
                "resolved_device": summary["device"],
                "prompt_set_count": summary["prompt_set_count"],
                "prompt_text_persisted": False,
                "raw_activations_logged": False,
                "raw_logits_logged": False,
            },
        )
        wandb.log(
            {
                "prompt_set_count": summary["prompt_set_count"],
                "activation_tensor_count": summary["activation_tensor_count"],
                "behavior_row_count": summary["behavior_row_count"],
                "activation_sha256_present": int(bool(artifact_checksums["activation"].get("sha256"))),
                "behavior_sha256_present": int(bool(artifact_checksums["behavior"].get("sha256"))),
                "metric_bundle_sha256_present": int(bool(artifact_checksums["metric_bundle"].get("sha256"))),
            }
        )
        telemetry_status["status"] = "logged"
        telemetry_status["run_id"] = run.id
        telemetry_status["run_name"] = summary["run_id"]
    except Exception as error:
        telemetry_status["status"] = "failed"
        telemetry_status["error"] = error.__class__.__name__
        telemetry_status["error_message"] = str(error)
    finally:
        if run is not None:
            run.finish()
    return telemetry_status


def run_cyclic_benchmark_payload(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    paths = default_lab_paths()
    ensure_lab_dirs(paths, repo_root)
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)

    plan = build_cyclic_benchmark_execution_plan(
        repo_root=repo_root,
        run_manifest_path=Path(args.run_manifest).resolve(),
        split_manifest_path=Path(args.split_manifest).resolve(),
        gate_report_path=Path(args.gate_report).resolve(),
        report_package_path=Path(args.report_package).resolve(),
        output_dir=output_dir,
        prompt_set_ids=args.prompt_sets,
    )
    plan_path = write_execution_plan(plan, output_dir)

    model_ref = plan["model_ref"]
    model_id = model_ref["model_id"]
    revision = model_ref["model_revision"]
    layer_indices = [int(value) for value in plan["frame_policy"]["layer_indices"]]
    hf_hub_cache = Path(args.hf_hub_cache).expanduser().resolve() if args.hf_hub_cache else paths.hf_hub_cache.resolve()
    assert_path_outside_repo(hf_hub_cache, repo_root)
    snapshot_path = model_cache_snapshot_path(hf_hub_cache, model_id, revision)
    if not snapshot_path.exists():
        raise RuntimeError(f"expected downloaded model snapshot at {snapshot_path}")
    device = select_torch_device(args.device)
    created_at = utc_timestamp()
    run_id = stable_payload_run_id(
        benchmark_id=plan["benchmark_id"],
        run_manifest_id=plan["run_manifest_id"],
        model_id=model_id,
        revision=revision,
        created_at=created_at,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=str(hf_hub_cache), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, cache_dir=str(hf_hub_cache), local_files_only=True
    )
    model.to(device)
    model.eval()

    all_activation_tensors: dict[str, torch.Tensor] = {}
    all_behavior_rows: list[dict[str, Any]] = []
    distance_summaries: dict[str, list[dict[str, Any]]] = {}
    for prompt_item in plan["prompt_sets"]:
        prompt_set = load_prompt_set(repo_root, prompt_item["prompt_set_id"])
        encoded = tokenizer(prompt_set.prompt_texts, return_tensors="pt", padding=True)
        encoded = move_batch_to_device(encoded, device)
        with torch.inference_mode():
            outputs = model(**encoded, output_hidden_states=True)
        all_activation_tensors.update(
            activation_tensors_for_prompt_set(
                prompt_set=prompt_set,
                hidden_states=outputs.hidden_states,
                attention_mask=encoded["attention_mask"],
                layer_indices=layer_indices,
            )
        )
        all_behavior_rows.extend(
            behavior_rows_from_logits(
                prompt_set=prompt_set,
                logits=outputs.logits,
                attention_mask=encoded["attention_mask"],
                decode_token=lambda token_id: tokenizer.decode([token_id]),
                top_k=args.top_k,
            )
        )
        distance_summaries[prompt_set.prompt_set_id] = summarize_pairwise_distances(
            outputs.hidden_states, layer_indices, prompt_set, encoded["attention_mask"]
        )

    metric_bundle = metric_bundle_payload(
        benchmark_id=plan["benchmark_id"],
        model_ref=model_ref,
        frame_policy=plan["frame_policy"],
        distance_summaries_by_prompt_set=distance_summaries,
    )
    artifacts = write_payload_artifacts(
        output_dir=output_dir,
        frame_policy=plan["frame_policy"],
        activation_tensors=all_activation_tensors,
        behavior_rows=all_behavior_rows,
        metric_bundle=metric_bundle,
    )
    summary = {
        "schema_version": PAYLOAD_RUN_SUMMARY_SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": created_at,
        "benchmark_id": plan["benchmark_id"],
        "run_manifest_id": plan["run_manifest_id"],
        "plan_path": str(plan_path),
        "model_snapshot_path": str(snapshot_path),
        "hf_hub_cache": str(hf_hub_cache),
        "prompt_set_count": len(plan["prompt_sets"]),
        "device": str(device),
        "requested_device": args.device,
        "activation_tensor_count": len(all_activation_tensors),
        "behavior_row_count": len(all_behavior_rows),
        "artifacts": artifacts,
        "prompt_text_persisted": False,
        "raw_payloads_in_git": False,
        "claim_classification": "payload_run_not_benchmark_evidence_until_gated",
        "limitations": [
            "payload run summary only; validate emitted manifests before claims",
            "raw payloads are outside Git and require benchmark gate evaluation",
        ],
    }
    summary["wandb"] = maybe_log_cyclic_wandb(paths, plan, summary)
    summary_path = output_dir / "payload_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": str(summary_path), "artifacts": artifacts}, indent=2, sort_keys=True))
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the contract-aligned Pythia cyclic benchmark payload extraction.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--run-manifest", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--gate-report", required=True, type=Path)
    parser.add_argument("--report-package", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--hf-hub-cache", type=Path)
    parser.add_argument("--prompt-set", action="append", dest="prompt_sets")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", choices=sorted(ALLOWED_DEVICES), default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    run_cyclic_benchmark_payload(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
