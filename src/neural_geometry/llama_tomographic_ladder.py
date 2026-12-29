from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, default_lab_paths, utc_timestamp
from neural_geometry.tomographic_scan import write_json


LLAMA_LADDER_SCHEMA_VERSION = "sno.llama_tomographic_ladder_plan.v0"
LLAMA_LADDER_EVIDENCE_CLASS = "DIAGNOSTIC_LLAMA_TOMOGRAPHIC_LADDER_PLAN"
LLAMA_LADDER_CLAIM_CLASSIFICATION = "llama_tomographic_ladder_plan_not_model_evidence"
LLAMA_L0_PREFLIGHT_SCHEMA_VERSION = "sno.llama_l0_registry_preflight.v0"
LLAMA_L0_PREFLIGHT_EVIDENCE_CLASS = "DIAGNOSTIC_LLAMA_L0_REGISTRY_PREFLIGHT"
LLAMA_L0_PREFLIGHT_CLAIM_CLASSIFICATION = "llama_registry_preflight_not_model_evidence"


DEFAULT_LLAMA_CANDIDATES = [
    {
        "model_key": "tinyllama_1_1b_chat_v1",
        "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "family": "llama_causal_lm",
        "parameter_scale_billions": 1.1,
        "access_class": "public_candidate",
        "requires_auth": False,
        "role": "public_llama_runner_plumbing_smoke",
        "scientific_anchor": False,
    },
    {
        "model_key": "llama3_2_1b",
        "model_id": "meta-llama/Llama-3.2-1B",
        "family": "llama_causal_lm",
        "parameter_scale_billions": 1.0,
        "access_class": "gated_manual_candidate",
        "requires_auth": True,
        "role": "small_llama_family_science_candidate",
        "scientific_anchor": True,
    },
    {
        "model_key": "llama3_2_3b",
        "model_id": "meta-llama/Llama-3.2-3B",
        "family": "llama_causal_lm",
        "parameter_scale_billions": 3.0,
        "access_class": "gated_manual_candidate",
        "requires_auth": True,
        "role": "mid_llama_family_science_candidate",
        "scientific_anchor": True,
    },
    {
        "model_key": "llama3_1_8b",
        "model_id": "meta-llama/Meta-Llama-3.1-8B",
        "family": "llama_causal_lm",
        "parameter_scale_billions": 8.0,
        "access_class": "gated_manual_candidate",
        "requires_auth": True,
        "role": "larger_llama_family_science_candidate",
        "scientific_anchor": True,
    },
]


DEFAULT_L1_PANELS = [
    "weekdays_v0",
    "weekdays_shuffled_labels_v0",
    "months_v0",
    "months_shuffled_labels_v0",
    "letters_multitemplate_v0",
    "letters_multitemplate_shuffled_labels_v0",
]


def _snapshot_roots(hf_hub_cache: Path, model_id: str) -> list[Path]:
    cache_name = "models--" + model_id.replace("/", "--")
    snapshots = hf_hub_cache / cache_name / "snapshots"
    if not snapshots.exists():
        return []
    return sorted(path for path in snapshots.iterdir() if path.is_dir())


def _config_summary(snapshot: Path) -> dict[str, Any] | None:
    config = snapshot / "config.json"
    if not config.exists():
        return None
    payload = json.loads(config.read_text())
    layer_count = payload.get("num_hidden_layers")
    hidden_state_tensor_count = int(layer_count) + 1 if isinstance(layer_count, int) else None
    return {
        "config_path": str(config),
        "model_type": payload.get("model_type"),
        "architectures": payload.get("architectures"),
        "num_hidden_layers": layer_count,
        "hidden_state_tensor_count": hidden_state_tensor_count,
        "default_dense_layers": _dense_layers(hidden_state_tensor_count) if hidden_state_tensor_count else None,
    }


def _registry_entry_candidate(candidate: dict[str, Any], revision: str, config: dict[str, Any]) -> dict[str, Any]:
    hidden_state_tensor_count = config["hidden_state_tensor_count"]
    return {
        "model_key": candidate["model_key"],
        "model_id": candidate["model_id"],
        "revision": revision,
        "family": candidate["family"],
        "hidden_state_tensor_count": hidden_state_tensor_count,
        "default_layer_indices": config["default_dense_layers"],
        "role": candidate["role"],
        "access": "gated_manual" if candidate["requires_auth"] else "public",
        "interface": "causal_lm",
        "runner": "auto_model_for_causal_lm",
        "execution_tier": "llama_family_plan_only" if candidate["requires_auth"] else "architecture_portability_smoke",
        "requires_auth": candidate["requires_auth"],
        "runtime_notes": [
            "Registry candidate emitted by L0 preflight from local Hugging Face snapshot metadata only.",
            "Run L1 Llama smoke panels before using this model in atlas scans.",
            "Default layers are dense observer-frame anchors derived from config hidden-state count.",
        ],
    }


def _dense_layers(hidden_state_tensor_count: int) -> list[int]:
    final = max(hidden_state_tensor_count - 1, 0)
    return sorted({0, final // 4, final // 2, (3 * final) // 4, final})


def _candidate_entry(candidate: dict[str, Any], hf_hub_cache: Path, registry_keys: set[str]) -> dict[str, Any]:
    snapshots = _snapshot_roots(hf_hub_cache, candidate["model_id"])
    newest = snapshots[-1] if snapshots else None
    config = _config_summary(newest) if newest else None
    registry_present = candidate["model_key"] in registry_keys
    runner_compatible_in_principle = candidate["family"] == "llama_causal_lm"
    blockers: list[str] = []
    if candidate["requires_auth"]:
        blockers.append("manual Hugging Face gated access/token verification required")
    if not registry_present:
        blockers.append("model is not yet pinned in protocols/models/small_causal_lms_v0.json")
    if not snapshots:
        blockers.append("local Hugging Face snapshot not present")
    if config is None:
        blockers.append("local config.json not available for hidden-state layer policy verification")
    readiness = "ready_for_l1_smoke" if not blockers and runner_compatible_in_principle else "plan_only_until_blockers_resolved"
    return {
        **candidate,
        "interface": "causal_lm",
        "runner": "auto_model_for_causal_lm",
        "revision_policy": "pin_exact_snapshot_revision_before_execution",
        "registry_present": registry_present,
        "runner_compatible_in_principle": runner_compatible_in_principle,
        "local_cache": {
            "snapshot_count": len(snapshots),
            "snapshot_paths": [str(path) for path in snapshots],
            "selected_snapshot_path": str(newest) if newest else None,
            "config_summary": config,
        },
        "readiness": readiness,
        "blocking_reasons": blockers,
        "download_command": f"hf download {candidate['model_id']} --cache-dir \"$HF_HUB_CACHE\"",
        "registry_requirement": {
            "required_before_execution": True,
            "fields": ["model_key", "model_id", "revision", "family", "hidden_state_tensor_count", "default_layer_indices", "role", "access", "interface", "runner", "requires_auth"],
        },
    }


def build_llama_ladder_plan(*, repo_root: Path, hf_hub_cache: Path | None = None) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    cache = (hf_hub_cache or default_lab_paths().hf_hub_cache).expanduser().resolve()
    registry_path = repo_root / "protocols" / "models" / "small_causal_lms_v0.json"
    registry_payload = json.loads(registry_path.read_text())
    registry_models = [item for item in registry_payload.get("models", []) if isinstance(item, dict)]
    registry_keys = {item["model_key"] for item in registry_models}
    entries = [_candidate_entry(candidate, cache, registry_keys) for candidate in DEFAULT_LLAMA_CANDIDATES]
    excluded_registry_entries = [
        {
            "model_key": item.get("model_key"),
            "model_id": item.get("model_id"),
            "family": item.get("family"),
            "interface": item.get("interface"),
            "runner": item.get("runner"),
            "exclusion_reason": "not a causal-LM runner candidate for this ladder; keep plan-only until a compatible runner exists",
        }
        for item in registry_models
        if "llama" in str(item.get("model_id", "")).lower()
        and item.get("runner") != "auto_model_for_causal_lm"
    ]
    readiness_counts: dict[str, int] = {}
    for entry in entries:
        readiness_counts[entry["readiness"]] = readiness_counts.get(entry["readiness"], 0) + 1
    return {
        "schema_version": LLAMA_LADDER_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": LLAMA_LADDER_EVIDENCE_CLASS,
        "claim_classification": LLAMA_LADDER_CLAIM_CLASSIFICATION,
        "hf_hub_cache": str(cache),
        "registry_path": str(registry_path),
        "candidate_count": len(entries),
        "readiness_counts": readiness_counts,
        "candidates": entries,
        "excluded_registry_entries": excluded_registry_entries,
        "stages": [
            {
                "stage_id": "L0_registry_cache_preflight",
                "purpose": "resolve access, local cache, config, revision pin, and registry entry before inference",
                "exit_criteria": ["exact revision pinned", "config.json inspected", "registry entry validates", "outside-Git output roots declared"],
            },
            {
                "stage_id": "L1_llama_runner_smoke",
                "purpose": "run minimal known-geometry positive/control panels after L0 passes",
                "prompt_panels": DEFAULT_L1_PANELS,
            },
            {
                "stage_id": "L2_llama_z1_atlas",
                "purpose": "expand to full tomographic panel set only after L1 artifact contracts and controls are clean",
            },
        ],
        "limitations": [
            "ladder plan only; does not download, run inference, or validate Llama behavior",
            "Meta Llama entries may require gated access and exact revision pinning before registry execution",
            "TinyLlama is a runner plumbing candidate, not a scientific anchor for Llama-family claims",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def _load_registry_models(repo_root: Path) -> list[dict[str, Any]]:
    registry_path = repo_root / "protocols" / "models" / "small_causal_lms_v0.json"
    registry_payload = json.loads(registry_path.read_text())
    return [item for item in registry_payload.get("models", []) if isinstance(item, dict)]


def _l0_preflight_candidate(
    candidate: dict[str, Any],
    *,
    hf_hub_cache: Path,
    registry_by_key: dict[str, dict[str, Any]],
    confirmed_gated_access: set[str],
) -> dict[str, Any]:
    snapshots = _snapshot_roots(hf_hub_cache, candidate["model_id"])
    selected_snapshot = snapshots[-1] if snapshots else None
    config = _config_summary(selected_snapshot) if selected_snapshot else None
    blockers: list[str] = []
    if candidate["requires_auth"] and candidate["model_key"] not in confirmed_gated_access:
        blockers.append("manual Hugging Face gated access confirmation not supplied")
    if selected_snapshot is None:
        blockers.append("local Hugging Face snapshot not present")
    if len(snapshots) > 1:
        blockers.append("multiple local snapshots present; choose and pin an exact revision deliberately")
    if config is None:
        blockers.append("local config.json not available for hidden-state layer policy verification")
    elif config.get("model_type") != "llama":
        blockers.append(f"local config model_type is not llama: {config.get('model_type')!r}")
    elif not isinstance(config.get("hidden_state_tensor_count"), int):
        blockers.append("local config does not expose integer hidden-state tensor count")
    existing_entry = registry_by_key.get(candidate["model_key"])
    registry_entry_candidate = (
        _registry_entry_candidate(candidate, selected_snapshot.name, config)
        if selected_snapshot is not None and config is not None and isinstance(config.get("hidden_state_tensor_count"), int)
        else None
    )
    if existing_entry is not None and registry_entry_candidate is not None:
        comparable_keys = ["model_id", "revision", "family", "hidden_state_tensor_count", "default_layer_indices", "runner"]
        mismatches = [key for key in comparable_keys if existing_entry.get(key) != registry_entry_candidate.get(key)]
        if mismatches:
            blockers.append(f"existing registry entry differs from local preflight candidate on: {', '.join(mismatches)}")
    readiness = "registry_entry_ready" if not blockers and registry_entry_candidate is not None else "blocked"
    return {
        "model_key": candidate["model_key"],
        "model_id": candidate["model_id"],
        "family": candidate["family"],
        "role": candidate["role"],
        "scientific_anchor": candidate["scientific_anchor"],
        "requires_auth": candidate["requires_auth"],
        "gated_access_confirmed": candidate["model_key"] in confirmed_gated_access,
        "registry_present": existing_entry is not None,
        "selected_revision": selected_snapshot.name if selected_snapshot else None,
        "local_cache": {
            "snapshot_count": len(snapshots),
            "snapshot_paths": [str(path) for path in snapshots],
            "selected_snapshot_path": str(selected_snapshot) if selected_snapshot else None,
            "config_summary": config,
        },
        "registry_entry_candidate": registry_entry_candidate,
        "readiness": readiness,
        "blocking_reasons": blockers,
    }


def build_llama_l0_registry_preflight(
    *,
    repo_root: Path,
    hf_hub_cache: Path | None = None,
    confirmed_gated_access: list[str] | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    cache = (hf_hub_cache or default_lab_paths().hf_hub_cache).expanduser().resolve()
    registry_path = repo_root / "protocols" / "models" / "small_causal_lms_v0.json"
    registry_models = _load_registry_models(repo_root)
    registry_by_key = {item["model_key"]: item for item in registry_models}
    confirmed = set(confirmed_gated_access or [])
    unknown_confirmations = sorted(confirmed - {candidate["model_key"] for candidate in DEFAULT_LLAMA_CANDIDATES})
    entries = [
        _l0_preflight_candidate(
            candidate,
            hf_hub_cache=cache,
            registry_by_key=registry_by_key,
            confirmed_gated_access=confirmed,
        )
        for candidate in DEFAULT_LLAMA_CANDIDATES
    ]
    readiness_counts: dict[str, int] = {}
    for entry in entries:
        readiness_counts[entry["readiness"]] = readiness_counts.get(entry["readiness"], 0) + 1
    global_blockers = [
        f"unknown gated-access confirmation model_key: {model_key}" for model_key in unknown_confirmations
    ]
    return {
        "schema_version": LLAMA_L0_PREFLIGHT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": LLAMA_L0_PREFLIGHT_EVIDENCE_CLASS,
        "claim_classification": LLAMA_L0_PREFLIGHT_CLAIM_CLASSIFICATION,
        "registry_path": str(registry_path),
        "hf_hub_cache": str(cache),
        "candidate_count": len(entries),
        "readiness_counts": readiness_counts,
        "confirmed_gated_access_model_keys": sorted(confirmed),
        "global_blocking_reasons": global_blockers,
        "candidates": entries,
        "next_stage_rule": "Only candidates with readiness=registry_entry_ready may be manually copied into the registry, then validated, then used for L1 smoke panels.",
        "limitations": [
            "preflight only; does not download models, run inference, compute activations, or validate Llama behavior",
            "registry_entry_candidate fields come only from candidate declarations and local config metadata",
            "gated access confirmation is caller-declared and must be operationally verified outside this metadata artifact",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or deployment readiness",
        ],
    }


def validate_llama_l0_registry_preflight(preflight: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if preflight.get("schema_version") != LLAMA_L0_PREFLIGHT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if preflight.get("evidence_class") != LLAMA_L0_PREFLIGHT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if preflight.get("claim_classification") != LLAMA_L0_PREFLIGHT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if preflight.get("global_blocking_reasons"):
        errors.append("global_blocking_reasons_present")
    candidates = preflight.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        errors.append("missing_candidates")
    else:
        for candidate in candidates:
            if not isinstance(candidate, dict):
                errors.append("candidate_not_object")
                continue
            readiness = candidate.get("readiness")
            if readiness not in {"blocked", "registry_entry_ready"}:
                errors.append(f"invalid_readiness:{candidate.get('model_key')}")
            registry_entry = candidate.get("registry_entry_candidate")
            if readiness == "registry_entry_ready":
                if not isinstance(registry_entry, dict):
                    errors.append(f"missing_registry_entry_candidate:{candidate.get('model_key')}")
                elif registry_entry.get("runner") != "auto_model_for_causal_lm":
                    errors.append(f"invalid_runner:{candidate.get('model_key')}")
    serialized = json.dumps(preflight, sort_keys=True).lower()
    for marker in ["api_key", "password", "secret", "production ready", "validated sno"]:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.llama_l0_registry_preflight_validation.v0",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "candidate_count": len(candidates) if isinstance(candidates, list) else 0,
        "readiness_counts": preflight.get("readiness_counts", {}),
    }


def validate_llama_ladder_plan(plan: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if plan.get("schema_version") != LLAMA_LADDER_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if plan.get("evidence_class") != LLAMA_LADDER_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if plan.get("claim_classification") != LLAMA_LADDER_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    candidates = plan.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        errors.append("missing_candidates")
    else:
        for candidate in candidates:
            if candidate.get("runner") != "auto_model_for_causal_lm":
                errors.append("invalid_runner")
            if candidate.get("revision_policy") != "pin_exact_snapshot_revision_before_execution":
                errors.append("missing_revision_policy")
    serialized = json.dumps(plan, sort_keys=True).lower()
    for marker in ["api_key", "password", "secret", "production ready", "validated sno"]:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.llama_tomographic_ladder_plan_validation.v0",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "candidate_count": len(candidates) if isinstance(candidates, list) else 0,
        "readiness_counts": plan.get("readiness_counts", {}),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only Llama tomographic ladder preflight plan.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--hf-hub-cache", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    plan = build_llama_ladder_plan(repo_root=args.repo_root, hf_hub_cache=args.hf_hub_cache)
    validation = validate_llama_ladder_plan(plan)
    if not validation["valid"]:
        raise ValueError(f"invalid Llama ladder plan: {validation['errors']}")
    write_json(output, plan)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only Llama tomographic ladder plan.")
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_llama_ladder_plan(json.loads(args.plan.read_text())))


def l0_preflight_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only Llama L0 registry preflight artifact.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--hf-hub-cache", type=Path)
    parser.add_argument("--confirm-gated-access", action="append", default=[])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    preflight = build_llama_l0_registry_preflight(
        repo_root=args.repo_root,
        hf_hub_cache=args.hf_hub_cache,
        confirmed_gated_access=args.confirm_gated_access,
    )
    validation = validate_llama_l0_registry_preflight(preflight)
    if not validation["valid"]:
        raise ValueError(f"invalid Llama L0 preflight: {validation['errors']}")
    write_json(output, preflight)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_l0_preflight_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only Llama L0 registry preflight artifact.")
    parser.add_argument("--preflight", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_llama_l0_registry_preflight(json.loads(args.preflight.read_text())))
