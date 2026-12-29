from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.model_registry import DEFAULT_REGISTRY_ID, ModelSpec, load_model_registry, model_registry_path
from neural_geometry.prompt_sets import load_prompt_set, prompt_set_path
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, default_lab_paths, model_cache_snapshot_path, utc_timestamp


SCAN_PLAN_SCHEMA_VERSION = "sno.tomographic_scan_plan.v0"
SCAN_PLAN_EVIDENCE_CLASS = "DIAGNOSTIC_SCAN_PLAN"
SCAN_PLAN_CLAIM_CLASSIFICATION = "tomographic_scan_plan_not_model_evidence"
SCAN_READOUT_SCHEMA_VERSION = "sno.tomographic_scan_readout.v0"
SCAN_READOUT_EVIDENCE_CLASS = "DIAGNOSTIC_SCAN_READOUT"
SCAN_READOUT_CLAIM_CLASSIFICATION = "tomographic_scan_readout_not_benchmark_evidence"

PYTHIA_FAMILY_MODEL_KEYS = [
    "pythia70m",
    "pythia160m",
    "pythia410m",
    "pythia1b",
    "pythia1_4b",
    "pythia2_8b",
    "pythia6_9b",
    "pythia12b",
]

DEFAULT_SCAN_PANELS = [
    {"prompt_set_id": "weekdays_v0", "role": "known_geometry_positive", "panel_family": "lexical_cycle"},
    {"prompt_set_id": "weekdays_shuffled_labels_v0", "role": "shuffled_control", "panel_family": "lexical_cycle"},
    {"prompt_set_id": "months_v0", "role": "known_geometry_positive", "panel_family": "lexical_cycle"},
    {"prompt_set_id": "months_shuffled_labels_v0", "role": "shuffled_control", "panel_family": "lexical_cycle"},
    {"prompt_set_id": "letters_multitemplate_v0", "role": "known_geometry_positive", "panel_family": "line_order"},
    {"prompt_set_id": "letters_multitemplate_shuffled_labels_v0", "role": "shuffled_control", "panel_family": "line_order"},
    {
        "prompt_set_id": "months_offset_addition_multitemplate_v0",
        "role": "operation_probe_positive",
        "panel_family": "operation_result_geometry",
    },
    {
        "prompt_set_id": "months_offset_addition_multitemplate_shuffled_labels_v0",
        "role": "shuffled_control",
        "panel_family": "operation_result_geometry",
    },
    {
        "prompt_set_id": "months_offset_addition_multitemplate_answered_v0",
        "role": "answer_visible_upper_bound",
        "panel_family": "answer_identity_geometry",
    },
    {
        "prompt_set_id": "months_offset_addition_multitemplate_answered_shuffled_labels_v0",
        "role": "shuffled_control",
        "panel_family": "answer_identity_geometry",
    },
    {
        "prompt_set_id": "months_offset_addition_multitemplate_choices_v0",
        "role": "answer_choice_operation_probe",
        "panel_family": "operation_result_geometry",
    },
    {
        "prompt_set_id": "months_offset_addition_multitemplate_choices_shuffled_labels_v0",
        "role": "shuffled_control",
        "panel_family": "operation_result_geometry",
    },
]

ALLOWED_LAYER_POLICIES = {"model_registry_default_layer_indices", "regional_dense_layer_indices"}


def _split_csv(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _model_ready_entry(spec: ModelSpec, *, hf_hub_cache: Path) -> dict[str, Any]:
    snapshot_path = model_cache_snapshot_path(hf_hub_cache, spec.model_id, spec.revision)
    snapshot_present = snapshot_path.exists()
    runner_compatible = spec.interface == "causal_lm" and spec.runner == "auto_model_for_causal_lm" and not spec.requires_auth
    if not runner_compatible:
        readiness = "plan_only_runner_gap"
    elif snapshot_present:
        readiness = "ready_for_local_scan"
    else:
        readiness = "ready_after_cache_download"
    return {
        "model_key": spec.model_key,
        "model_id": spec.model_id,
        "revision": spec.revision,
        "family": spec.family,
        "role": spec.role,
        "execution_tier": spec.execution_tier,
        "hidden_state_tensor_count": spec.hidden_state_tensor_count,
        "default_layer_indices": spec.default_layer_indices,
        "runner_compatible": runner_compatible,
        "requires_auth": spec.requires_auth,
        "local_cache": {"snapshot_path": str(snapshot_path), "snapshot_present": snapshot_present},
        "readiness": readiness,
        "runtime_notes": spec.runtime_notes,
    }


def _panel_entry(repo_root: Path, item: dict[str, str]) -> dict[str, Any]:
    prompt_set = load_prompt_set(repo_root, item["prompt_set_id"])
    return {
        "prompt_set_id": prompt_set.prompt_set_id,
        "prompt_set_sha256": prompt_set.checksum,
        "path": str(prompt_set_path(repo_root, prompt_set.prompt_set_id)),
        "role": item["role"],
        "panel_family": item["panel_family"],
        "concept_family": prompt_set.concept_family,
        "ground_truth_topology": prompt_set.ground_truth_topology,
        "operation_type": prompt_set.operation.get("type") if prompt_set.operation else None,
        "structure_type": prompt_set.structure.get("type") if prompt_set.structure else None,
        "prompt_count": len(prompt_set.prompt_ids),
    }


def _frame_id(model_key: str, prompt_set_id: str) -> str:
    return f"{model_key}__{prompt_set_id}__default_layers__final_token"


def _command(model_key: str, prompt_set_id: str) -> str:
    return _command_with_layers(model_key, prompt_set_id, None)


def _command_with_layers(model_key: str, prompt_set_id: str, layers: list[int] | None) -> str:
    layer_arg = f" --layers {','.join(str(layer) for layer in layers)}" if layers else ""
    return (
        f"NG_RUN_ROOT=\"$NG_RUN_ROOT\" NG_REPORT_ROOT=\"$NG_REPORT_ROOT\" WANDB_MODE=offline "
        f"uv run ng-smoke-gpt2 --model-key {model_key} --prompt-set {prompt_set_id}{layer_arg} --structure-report"
    )


def regional_dense_layer_indices(hidden_state_tensor_count: int) -> list[int]:
    if hidden_state_tensor_count < 2:
        return [0]
    final = hidden_state_tensor_count - 1
    candidates = [0, final // 4, final // 2, (3 * final) // 4, final]
    return sorted(set(candidates))


def layer_indices_for_policy(model: dict[str, Any], layer_policy: str) -> list[int]:
    if layer_policy == "model_registry_default_layer_indices":
        return list(model["default_layer_indices"])
    if layer_policy == "regional_dense_layer_indices":
        return regional_dense_layer_indices(int(model["hidden_state_tensor_count"]))
    raise ValueError(f"unsupported layer_policy: {layer_policy!r}")


def build_scan_plan(
    *,
    repo_root: Path,
    registry_id: str = DEFAULT_REGISTRY_ID,
    model_keys: list[str] | None = None,
    prompt_set_ids: list[str] | None = None,
    scan_id: str = "pythia_family_baseline_tomographic_scan_v0",
    resolution_level: str = "Z1_COARSE_MORPHOLOGY",
    layer_policy: str = "model_registry_default_layer_indices",
    hf_hub_cache: Path | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    cache_root = (hf_hub_cache or default_lab_paths().hf_hub_cache).expanduser().resolve()
    if layer_policy not in ALLOWED_LAYER_POLICIES:
        raise ValueError(f"unsupported layer_policy: {layer_policy!r}")
    registry = load_model_registry(repo_root, registry_id)
    selected_model_keys = model_keys or PYTHIA_FAMILY_MODEL_KEYS
    unknown_models = sorted(set(selected_model_keys) - set(registry))
    if unknown_models:
        raise ValueError(f"unknown model keys: {unknown_models}")
    if prompt_set_ids is None:
        selected_panels = list(DEFAULT_SCAN_PANELS)
    else:
        known_panels = {item["prompt_set_id"]: item for item in DEFAULT_SCAN_PANELS}
        selected_panels = [
            known_panels.get(prompt_set_id, {"prompt_set_id": prompt_set_id, "role": "custom_panel", "panel_family": "custom"})
            for prompt_set_id in prompt_set_ids
        ]
    models = [_model_ready_entry(registry[key], hf_hub_cache=cache_root) for key in selected_model_keys]
    panels = [_panel_entry(repo_root, item) for item in selected_panels]
    observer_frames: list[dict[str, Any]] = []
    for model in models:
        for panel in panels:
            layer_indices = layer_indices_for_policy(model, layer_policy)
            observer_frames.append(
                {
                    "frame_id": _frame_id(model["model_key"], panel["prompt_set_id"]),
                    "model_key": model["model_key"],
                    "prompt_set_id": panel["prompt_set_id"],
                    "layer_policy": layer_policy,
                    "layer_indices": layer_indices,
                    "token_position": "final_token",
                    "metric_family": "cosine_and_euclidean_pairwise_distance",
                    "resolution_level": resolution_level,
                    "role": panel["role"],
                    "panel_family": panel["panel_family"],
                    "command": _command_with_layers(model["model_key"], panel["prompt_set_id"], layer_indices if layer_policy != "model_registry_default_layer_indices" else None),
                    "runnable_now": bool(model["runner_compatible"] and model["local_cache"]["snapshot_present"]),
                }
            )
    readiness_counts: dict[str, int] = {}
    for model in models:
        readiness_counts[model["readiness"]] = readiness_counts.get(model["readiness"], 0) + 1
    return {
        "schema_version": SCAN_PLAN_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "scan_id": scan_id,
        "evidence_class": SCAN_PLAN_EVIDENCE_CLASS,
        "claim_classification": SCAN_PLAN_CLAIM_CLASSIFICATION,
        "registry_id": registry_id,
        "registry_path": str(model_registry_path(repo_root, registry_id)),
        "hf_hub_cache": str(cache_root),
        "resolution_level": resolution_level,
        "layer_policy": layer_policy,
        "model_count": len(models),
        "prompt_panel_count": len(panels),
        "observer_frame_count": len(observer_frames),
        "readiness_counts": readiness_counts,
        "models": models,
        "prompt_panels": panels,
        "observer_frames": observer_frames,
        "controls": [panel for panel in panels if "control" in panel["role"]],
        "zoom_policy": {
            "coarse_scan_first": True,
            "zoom_targets": [
                "passing positives with failing controls",
                "control-contaminated passes",
                "high residual or unknown OSTR candidates",
                "missing or behavior-weak regions that block geometry interpretation",
            ],
        },
        "limitations": [
            "scan plan only; does not run model inference or validate model behavior",
            "baseline tomographic scans are diagnostic survey artifacts, not benchmark evidence",
            "commands must write generated artifacts outside Git through NG_RUN_ROOT and NG_REPORT_ROOT",
            "known-geometry panels are calibration landmarks, not the full native geometry of a model",
            "does not validate SNO, topology recovery, global locality, behavior alignment, steering, or production readiness",
        ],
    }


def validate_scan_plan(plan: dict[str, Any]) -> dict[str, Any]:
    if plan.get("schema_version") != SCAN_PLAN_SCHEMA_VERSION:
        raise ValueError("unsupported tomographic scan plan schema")
    if plan.get("evidence_class") != SCAN_PLAN_EVIDENCE_CLASS:
        raise ValueError("invalid scan plan evidence_class")
    if plan.get("claim_classification") != SCAN_PLAN_CLAIM_CLASSIFICATION:
        raise ValueError("invalid scan plan claim_classification")
    frames = plan.get("observer_frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("scan plan must contain observer frames")
    for frame in frames:
        if not isinstance(frame, dict) or not frame.get("frame_id"):
            raise ValueError("scan frame is missing frame_id")
        if not isinstance(frame.get("command"), str) or "--structure-report" not in frame["command"]:
            raise ValueError(f"scan frame {frame.get('frame_id')} has invalid command")
        if frame.get("layer_policy") not in ALLOWED_LAYER_POLICIES:
            raise ValueError(f"scan frame {frame.get('frame_id')} has invalid layer_policy")
        if not isinstance(frame.get("layer_indices"), list) or not frame["layer_indices"]:
            raise ValueError(f"scan frame {frame.get('frame_id')} must declare layer_indices")
    return {
        "schema_version": "sno.tomographic_scan_plan_validation.v0",
        "scan_id": plan.get("scan_id"),
        "valid": True,
        "model_count": plan.get("model_count"),
        "prompt_panel_count": plan.get("prompt_panel_count"),
        "observer_frame_count": len(frames),
        "readiness_counts": plan.get("readiness_counts", {}),
        "layer_policy": plan.get("layer_policy"),
    }


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def _best_metric(report: dict[str, Any]) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for layer in report.get("layers", []):
        if not isinstance(layer, dict):
            continue
        for metric_name, metric in layer.get("metrics", {}).items():
            if not isinstance(metric, dict):
                continue
            candidate = {
                "layer_index": layer.get("layer_index"),
                "metric": metric_name,
                "observed_spearman": metric.get("observed_spearman"),
                "permutation_percentile": metric.get("permutation_percentile"),
                "passed_exploratory_gate": bool(metric.get("passed_exploratory_gate")),
            }
            key = (
                candidate["passed_exploratory_gate"],
                float(candidate["observed_spearman"] or -999.0),
                float(candidate["permutation_percentile"] or -999.0),
            )
            if best is None:
                best = candidate
            else:
                best_key = (
                    best["passed_exploratory_gate"],
                    float(best["observed_spearman"] or -999.0),
                    float(best["permutation_percentile"] or -999.0),
                )
                if key > best_key:
                    best = candidate
    return best


def build_scan_readout(*, plan: dict[str, Any], scan_root: Path) -> dict[str, Any]:
    validate_scan_plan(plan)
    manifests = sorted(scan_root.expanduser().resolve().glob("*/manifest.json"))
    rows: list[dict[str, Any]] = []
    by_pair = {(frame["model_key"], frame["prompt_set_id"]): frame for frame in plan["observer_frames"]}
    observed_keys: set[tuple[str, str]] = set()
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text())
        key = (str(manifest.get("model_key")), str(manifest.get("prompt_set_id")))
        frame = by_pair.get(key)
        structure_path = manifest.get("artifact_paths", {}).get("structure_recovery_report")
        structure_report = json.loads(Path(structure_path).read_text()) if structure_path and Path(structure_path).exists() else {}
        observed_keys.add(key)
        rows.append(
            {
                "frame_id": frame.get("frame_id") if frame else None,
                "model_key": key[0],
                "prompt_set_id": key[1],
                "role": frame.get("role") if frame else "unplanned_frame",
                "panel_family": frame.get("panel_family") if frame else "unplanned",
                "run_id": manifest.get("run_id"),
                "layer_indices": manifest.get("layer_indices"),
                "exploratory_gate_passed": bool(structure_report.get("exploratory_gate", {}).get("passed")),
                "best_metric": _best_metric(structure_report),
                "prompt_payload_persisted": bool(manifest.get("prompt_text_persisted")),
                "raw_payload_content_rendered": False,
            }
        )
    missing = [frame for frame in plan["observer_frames"] if (frame["model_key"], frame["prompt_set_id"]) not in observed_keys]
    pass_count = sum(1 for row in rows if row["exploratory_gate_passed"])
    return {
        "schema_version": SCAN_READOUT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "scan_id": plan.get("scan_id"),
        "source_plan_schema_version": plan.get("schema_version"),
        "evidence_class": SCAN_READOUT_EVIDENCE_CLASS,
        "claim_classification": SCAN_READOUT_CLAIM_CLASSIFICATION,
        "scan_root": str(scan_root.expanduser().resolve()),
        "planned_observer_frame_count": len(plan["observer_frames"]),
        "observed_frame_count": len(rows),
        "missing_frame_count": len(missing),
        "exploratory_gate_pass_count": pass_count,
        "exploratory_gate_fail_count": len(rows) - pass_count,
        "rows": rows,
        "missing_frames": [
            {"frame_id": frame["frame_id"], "model_key": frame["model_key"], "prompt_set_id": frame["prompt_set_id"]}
            for frame in missing
        ],
        "limitations": [
            "scan readout is metadata-only and diagnostic; it is not benchmark evidence",
            "reads existing manifest and structure recovery summaries without rendering raw model payload content or distance matrices",
            "exploratory gate pass/fail is a coarse morphology signal, not SNO validity or topology recovery",
            "missing frames and failed controls must remain visible before zooming or model-family scale-up",
        ],
    }


def plan_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only baseline tomographic scan plan.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--registry-id", default=DEFAULT_REGISTRY_ID)
    parser.add_argument("--model-key", action="append", dest="model_keys")
    parser.add_argument("--model-keys", dest="model_keys_csv")
    parser.add_argument("--prompt-set", action="append", dest="prompt_set_ids")
    parser.add_argument("--prompt-sets", dest="prompt_sets_csv")
    parser.add_argument("--scan-id", default="pythia_family_baseline_tomographic_scan_v0")
    parser.add_argument("--resolution-level", default="Z1_COARSE_MORPHOLOGY")
    parser.add_argument("--layer-policy", choices=sorted(ALLOWED_LAYER_POLICIES), default="model_registry_default_layer_indices")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    model_keys = args.model_keys or _split_csv(args.model_keys_csv)
    prompt_set_ids = args.prompt_set_ids or _split_csv(args.prompt_sets_csv)
    plan = build_scan_plan(
        repo_root=args.repo_root,
        registry_id=args.registry_id,
        model_keys=model_keys,
        prompt_set_ids=prompt_set_ids,
        scan_id=args.scan_id,
        resolution_level=args.resolution_level,
        layer_policy=args.layer_policy,
    )
    validate_scan_plan(plan)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, Path(args.repo_root).resolve())
    write_json(output, plan)
    print(json.dumps({"output": str(output), "valid": True, "observer_frame_count": plan["observer_frame_count"]}, indent=2, sort_keys=True))


def validate_plan_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only baseline tomographic scan plan.")
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args(argv)
    report = validate_scan_plan(json.loads(args.plan.read_text()))
    emit_validation_result(report)


def readout_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only tomographic scan readout from existing smoke artifacts.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--scan-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, repo_root)
    readout = build_scan_readout(plan=json.loads(args.plan.read_text()), scan_root=args.scan_root)
    write_json(output, readout)
    print(json.dumps({"output": str(output), "valid": True, "observed_frame_count": readout["observed_frame_count"]}, indent=2, sort_keys=True))
