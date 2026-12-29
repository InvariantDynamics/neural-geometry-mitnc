from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.model_registry import DEFAULT_REGISTRY_ID, ModelSpec, load_model_registry, model_registry_path
from neural_geometry.smoke_gpt2 import default_lab_paths, model_cache_snapshot_path


MODEL_LADDER_PLAN_SCHEMA_VERSION = "sno.model_ladder_plan.v0"
MODEL_LADDER_PLAN_EVIDENCE_CLASS = "MODEL_LADDER_PREFLIGHT"
MODEL_LADDER_PLAN_CLAIM_CLASSIFICATION = "model_ladder_preflight_not_benchmark_evidence"
MODEL_EXECUTION_PLAN_SCHEMA_VERSION = "sno.model_execution_plan.v0"
MODEL_EXECUTION_PLAN_EVIDENCE_CLASS = "MODEL_EXECUTION_PLAN"
MODEL_EXECUTION_PLAN_CLAIM_CLASSIFICATION = "execution_plan_not_model_evidence"
CURRENT_CYCLIC_RUNNER = "auto_model_for_causal_lm"
DEFAULT_EXECUTION_PROMPT_SETS = [
    "weekdays_v0",
    "weekdays_shuffled_labels_v0",
    "months_v0",
    "months_shuffled_labels_v0",
    "letters_multitemplate_v0",
    "letters_multitemplate_shuffled_labels_v0",
]


def model_harness_compatible(spec: ModelSpec) -> bool:
    return spec.interface == "causal_lm" and spec.runner == CURRENT_CYCLIC_RUNNER and not spec.requires_auth


def readiness_label(*, spec: ModelSpec, snapshot_present: bool) -> str:
    if not model_harness_compatible(spec):
        return "plan_only_runner_gap"
    if not snapshot_present:
        return "ready_after_cache_download"
    return "ready_for_local_payload"


def model_entry(spec: ModelSpec, *, hf_hub_cache: Path) -> dict[str, Any]:
    snapshot_path = model_cache_snapshot_path(hf_hub_cache, spec.model_id, spec.revision)
    snapshot_present = snapshot_path.exists()
    compatible = model_harness_compatible(spec)
    return {
        "model_key": spec.model_key,
        "model_id": spec.model_id,
        "revision": spec.revision,
        "family": spec.family,
        "role": spec.role,
        "access": spec.access,
        "requires_auth": spec.requires_auth,
        "interface": spec.interface,
        "runner": spec.runner,
        "execution_tier": spec.execution_tier,
        "hidden_state_tensor_count": spec.hidden_state_tensor_count,
        "default_layer_indices": spec.default_layer_indices,
        "current_cyclic_runner_compatible": compatible,
        "local_cache": {
            "snapshot_path": str(snapshot_path),
            "snapshot_present": snapshot_present,
        },
        "readiness": readiness_label(spec=spec, snapshot_present=snapshot_present),
        "runtime_notes": spec.runtime_notes,
    }


def summarize_entries(entries: list[dict[str, Any]]) -> dict[str, Any]:
    families = sorted({entry["family"] for entry in entries})
    readiness_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {}
    for entry in entries:
        readiness_counts[entry["readiness"]] = readiness_counts.get(entry["readiness"], 0) + 1
        family_counts[entry["family"]] = family_counts.get(entry["family"], 0) + 1
    return {
        "model_count": len(entries),
        "families": families,
        "family_counts": family_counts,
        "readiness_counts": readiness_counts,
        "current_cyclic_runner": CURRENT_CYCLIC_RUNNER,
        "current_runner_compatible_count": sum(1 for entry in entries if entry["current_cyclic_runner_compatible"]),
        "cached_compatible_count": sum(
            1
            for entry in entries
            if entry["current_cyclic_runner_compatible"] and entry["local_cache"]["snapshot_present"]
        ),
    }


def next_execution_candidates(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [entry for entry in entries if entry["current_cyclic_runner_compatible"]]
    return [
        {
            "model_key": entry["model_key"],
            "model_id": entry["model_id"],
            "readiness": entry["readiness"],
            "default_layer_indices": entry["default_layer_indices"],
            "snapshot_present": entry["local_cache"]["snapshot_present"],
        }
        for entry in candidates
    ]


def build_model_ladder_plan(
    *,
    repo_root: Path,
    registry_id: str = DEFAULT_REGISTRY_ID,
    model_keys: list[str] | None = None,
    hf_hub_cache: Path | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    cache_root = (hf_hub_cache or default_lab_paths().hf_hub_cache).expanduser().resolve()
    registry = load_model_registry(repo_root, registry_id)
    selected_keys = model_keys or list(registry)
    unknown = sorted(set(selected_keys) - set(registry))
    if unknown:
        allowed = ", ".join(sorted(registry))
        raise ValueError(f"unknown model keys for ladder plan: {unknown}; expected one of: {allowed}")
    entries = [model_entry(registry[key], hf_hub_cache=cache_root) for key in selected_keys]
    return {
        "schema_version": MODEL_LADDER_PLAN_SCHEMA_VERSION,
        "registry_id": registry_id,
        "registry_path": str(model_registry_path(repo_root, registry_id)),
        "evidence_class": MODEL_LADDER_PLAN_EVIDENCE_CLASS,
        "claim_classification": MODEL_LADDER_PLAN_CLAIM_CLASSIFICATION,
        "hf_hub_cache": str(cache_root),
        "summary": summarize_entries(entries),
        "models": entries,
        "next_execution_candidates": next_execution_candidates(entries),
        "limitations": [
            "preflight plan only; not benchmark evidence",
            "does not run model inference or compute activations, behavior rows, distances, metrics, or gates",
            "cache presence only checks local Hugging Face snapshot directories by pinned revision",
            "runner compatibility does not prove memory, device, tokenizer, or architecture execution success",
            "plan-only gated or multimodal entries require explicit access, local config verification, and a dedicated runner before execution",
        ],
    }


def validate_model_ladder_plan(plan: dict[str, Any]) -> dict[str, Any]:
    if plan.get("schema_version") != MODEL_LADDER_PLAN_SCHEMA_VERSION:
        raise ValueError(f"unsupported model ladder plan schema: {plan.get('schema_version')!r}")
    if plan.get("evidence_class") != MODEL_LADDER_PLAN_EVIDENCE_CLASS:
        raise ValueError("model ladder plan has invalid evidence_class")
    if plan.get("claim_classification") != MODEL_LADDER_PLAN_CLAIM_CLASSIFICATION:
        raise ValueError("model ladder plan has invalid claim_classification")
    models = plan.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("model ladder plan must contain at least one model")
    seen: set[str] = set()
    for entry in models:
        if not isinstance(entry, dict):
            raise ValueError("model ladder entries must be objects")
        model_key = entry.get("model_key")
        if not isinstance(model_key, str) or not model_key:
            raise ValueError("model ladder entry is missing model_key")
        if model_key in seen:
            raise ValueError(f"duplicate model ladder entry: {model_key}")
        seen.add(model_key)
        if entry.get("readiness") not in {
            "plan_only_runner_gap",
            "ready_after_cache_download",
            "ready_for_local_payload",
        }:
            raise ValueError(f"model ladder entry has invalid readiness for {model_key}")
        local_cache = entry.get("local_cache")
        if not isinstance(local_cache, dict) or not isinstance(local_cache.get("snapshot_present"), bool):
            raise ValueError(f"model ladder entry has invalid local_cache for {model_key}")
    return {
        "schema_version": "sno.model_ladder_plan_validation.v0",
        "valid": True,
        "model_count": len(models),
        "readiness_counts": plan.get("summary", {}).get("readiness_counts", {}),
    }


def write_model_ladder_plan(plan: dict[str, Any], output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return output


def build_execution_commands(*, model_key: str, model_id: str, revision: str, snapshot_present: bool, execution_root: Path) -> list[str]:
    commands: list[str] = []
    if not snapshot_present:
        commands.append(f'hf download {model_id} --revision {revision} --cache-dir "$HF_HUB_CACHE"')
    commands.extend(
        f"uv run ng-smoke-gpt2 --model-key {model_key} --prompt-set {prompt_set_id} --structure-report"
        for prompt_set_id in DEFAULT_EXECUTION_PROMPT_SETS
    )
    suite_spec = execution_root / f"letters_multitemplate_{model_key}_v0.json"
    suite_summary = execution_root / "generated" / f"letters_multitemplate_{model_key}_v0_suite_summary.json"
    report_package = execution_root / f"ng-smoke-suite-report-package-{model_key}"
    commands.extend(
        [
            f"uv run ng-build-smoke-suite-spec --repo-root . --model-key {model_key} --output {suite_spec}",
            f"uv run ng-validate-smoke-suite-spec --suite-spec {suite_spec}",
            f'uv run ng-smoke-suite-summary --suite-spec {suite_spec} --run-root "$NG_RUN_ROOT" --output {suite_summary}',
            f"uv run ng-smoke-suite-report-package --suite-summary {suite_summary} --output-dir {report_package}",
            f"uv run ng-validate-smoke-suite-report-package --report-dir {report_package}",
        ]
    )
    return commands


def build_model_execution_plan(
    *,
    repo_root: Path,
    model_key: str,
    registry_id: str = DEFAULT_REGISTRY_ID,
    hf_hub_cache: Path | None = None,
    execution_root: Path | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    cache_root = (hf_hub_cache or default_lab_paths().hf_hub_cache).expanduser().resolve()
    output_root = (execution_root or Path("/tmp") / f"ng-model-execution-{model_key}").expanduser().resolve()
    registry = load_model_registry(repo_root, registry_id)
    if model_key not in registry:
        allowed = ", ".join(sorted(registry))
        raise ValueError(f"unknown model key {model_key!r}; expected one of: {allowed}")
    spec = registry[model_key]
    entry = model_entry(spec, hf_hub_cache=cache_root)
    runner_compatible = bool(entry["current_cyclic_runner_compatible"])
    blocking_reasons: list[str] = []
    if not runner_compatible:
        blocking_reasons.append("model is not compatible with the current AutoModelForCausalLM smoke/cyclic runner")
    if spec.requires_auth:
        blocking_reasons.append("model requires gated or authenticated access before local execution")
    commands = (
        build_execution_commands(
            model_key=spec.model_key,
            model_id=spec.model_id,
            revision=spec.revision,
            snapshot_present=bool(entry["local_cache"]["snapshot_present"]),
            execution_root=output_root,
        )
        if runner_compatible
        else []
    )
    return {
        "schema_version": MODEL_EXECUTION_PLAN_SCHEMA_VERSION,
        "evidence_class": MODEL_EXECUTION_PLAN_EVIDENCE_CLASS,
        "claim_classification": MODEL_EXECUTION_PLAN_CLAIM_CLASSIFICATION,
        "registry_id": registry_id,
        "model_key": spec.model_key,
        "model_id": spec.model_id,
        "revision": spec.revision,
        "family": spec.family,
        "default_layer_indices": spec.default_layer_indices,
        "readiness": entry["readiness"],
        "runner_compatible": runner_compatible,
        "required_cache_snapshot": entry["local_cache"]["snapshot_path"],
        "snapshot_present": entry["local_cache"]["snapshot_present"],
        "execution_root": str(output_root),
        "prompt_sets": DEFAULT_EXECUTION_PROMPT_SETS,
        "commands": commands,
        "blocking_reasons": blocking_reasons,
        "limitations": [
            "execution plan only; not model evidence or benchmark evidence",
            "does not run model inference or compute activations, logits, distances, metrics, or gates",
            "commands reference public prompt-set IDs only and do not embed prompt text or raw payloads",
            "runner compatibility does not prove memory, device, tokenizer, or architecture execution success",
            "larger Pythia candidates should run smoke checks before cyclic benchmark payload execution",
            "plan-only gated or multimodal entries require explicit access, local config verification, and a dedicated runner before execution",
        ],
    }


def validate_model_execution_plan(plan: dict[str, Any]) -> dict[str, Any]:
    if plan.get("schema_version") != MODEL_EXECUTION_PLAN_SCHEMA_VERSION:
        raise ValueError(f"unsupported model execution plan schema: {plan.get('schema_version')!r}")
    if plan.get("evidence_class") != MODEL_EXECUTION_PLAN_EVIDENCE_CLASS:
        raise ValueError("model execution plan has invalid evidence_class")
    if plan.get("claim_classification") != MODEL_EXECUTION_PLAN_CLAIM_CLASSIFICATION:
        raise ValueError("model execution plan has invalid claim_classification")
    model_key = plan.get("model_key")
    if not isinstance(model_key, str) or not model_key:
        raise ValueError("model execution plan is missing model_key")
    if not isinstance(plan.get("default_layer_indices"), list) or not plan["default_layer_indices"]:
        raise ValueError("model execution plan must declare default_layer_indices")
    if not isinstance(plan.get("snapshot_present"), bool):
        raise ValueError("model execution plan must declare boolean snapshot_present")
    if not isinstance(plan.get("runner_compatible"), bool):
        raise ValueError("model execution plan must declare boolean runner_compatible")
    commands = plan.get("commands")
    if not isinstance(commands, list) or any(not isinstance(command, str) or not command for command in commands):
        raise ValueError("model execution plan commands must be a list of non-empty strings")
    prohibited = ["prompt_text", "activation", "activations", "logit", "logits", "tensor", "hidden_state"]
    command_text = "\n".join(commands).lower()
    leaked = [marker for marker in prohibited if marker in command_text]
    if leaked:
        raise ValueError(f"model execution plan commands contain raw-payload markers: {leaked}")
    if not plan["runner_compatible"] and commands:
        raise ValueError("runner-incompatible model execution plan must not include executable commands")
    return {
        "schema_version": "sno.model_execution_plan_validation.v0",
        "valid": True,
        "model_key": model_key,
        "command_count": len(commands),
        "runner_compatible": plan["runner_compatible"],
        "readiness": plan.get("readiness"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only model-ladder preflight plan.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--registry-id", default=DEFAULT_REGISTRY_ID)
    parser.add_argument("--hf-hub-cache", type=Path)
    parser.add_argument("--model-key", action="append", dest="model_keys")
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    plan = build_model_ladder_plan(
        repo_root=args.repo_root,
        registry_id=args.registry_id,
        model_keys=args.model_keys,
        hf_hub_cache=args.hf_hub_cache,
    )
    validation = validate_model_ladder_plan(plan)
    if args.output:
        path = write_model_ladder_plan(plan, args.output)
        print(json.dumps({"plan": str(path), "validation": validation}, indent=2, sort_keys=True))
    else:
        print(json.dumps(plan, indent=2, sort_keys=True))


def execution_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only model execution command plan.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--registry-id", default=DEFAULT_REGISTRY_ID)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--hf-hub-cache", type=Path)
    parser.add_argument("--execution-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    plan = build_model_execution_plan(
        repo_root=args.repo_root,
        registry_id=args.registry_id,
        model_key=args.model_key,
        hf_hub_cache=args.hf_hub_cache,
        execution_root=args.execution_root,
    )
    validation = validate_model_execution_plan(plan)
    if args.output:
        path = write_model_ladder_plan(plan, args.output)
        print(json.dumps({"plan": str(path), "validation": validation}, indent=2, sort_keys=True))
    else:
        print(json.dumps(plan, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
