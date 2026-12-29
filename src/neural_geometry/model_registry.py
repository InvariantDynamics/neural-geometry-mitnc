from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_REGISTRY_ID = "small_causal_lms_v0"
ALLOWED_MODEL_ACCESS = {"public", "gated_manual"}
ALLOWED_MODEL_INTERFACES = {"causal_lm", "image_text_to_text"}
ALLOWED_MODEL_RUNNERS = {"auto_model_for_causal_lm", "llama4_conditional_generation_plan_only"}
ALLOWED_EXECUTION_TIERS = {
    "small_smoke",
    "architecture_portability_smoke",
    "pythia_scale_candidate",
    "llama_family_plan_only",
}


@dataclass(frozen=True)
class ModelSpec:
    model_key: str
    model_id: str
    revision: str
    family: str
    hidden_state_tensor_count: int
    default_layer_indices: list[int]
    role: str
    access: str = "public"
    interface: str = "causal_lm"
    runner: str = "auto_model_for_causal_lm"
    execution_tier: str = "small_smoke"
    requires_auth: bool = False
    runtime_notes: list[str] = field(default_factory=list)


def model_registry_path(repo_root: Path, registry_id: str = DEFAULT_REGISTRY_ID) -> Path:
    if "/" in registry_id or ".." in registry_id:
        raise ValueError(f"invalid registry_id: {registry_id!r}")
    return repo_root / "protocols" / "models" / f"{registry_id}.json"


def load_model_registry(repo_root: Path, registry_id: str = DEFAULT_REGISTRY_ID) -> dict[str, ModelSpec]:
    path = model_registry_path(repo_root, registry_id)
    payload = json.loads(path.read_text())
    _validate_model_registry_payload(payload, registry_id, path)
    specs: dict[str, ModelSpec] = {}
    for item in payload["models"]:
        spec = ModelSpec(
            model_key=item["model_key"],
            model_id=item["model_id"],
            revision=item["revision"],
            family=item["family"],
            hidden_state_tensor_count=int(item["hidden_state_tensor_count"]),
            default_layer_indices=[int(value) for value in item["default_layer_indices"]],
            role=item["role"],
            access=item.get("access", "public"),
            interface=item.get("interface", "causal_lm"),
            runner=item.get("runner", "auto_model_for_causal_lm"),
            execution_tier=item.get("execution_tier", "small_smoke"),
            requires_auth=bool(item.get("requires_auth", False)),
            runtime_notes=list(item.get("runtime_notes", [])),
        )
        specs[spec.model_key] = spec
    return specs


def load_model_spec(repo_root: Path, model_key: str, registry_id: str = DEFAULT_REGISTRY_ID) -> ModelSpec:
    registry = load_model_registry(repo_root, registry_id)
    try:
        return registry[model_key]
    except KeyError as exc:
        allowed = ", ".join(sorted(registry))
        raise ValueError(f"unknown model key {model_key!r}; expected one of: {allowed}") from exc


def _validate_model_registry_payload(payload: dict[str, Any], registry_id: str, path: Path) -> None:
    required = ["schema_version", "registry_id", "evidence_class", "models"]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"model registry {path} is missing required fields: {missing}")
    if payload["schema_version"] != "sno.model_registry.v0":
        raise ValueError(f"unsupported model registry schema: {payload['schema_version']!r}")
    if payload["registry_id"] != registry_id:
        raise ValueError(f"model registry ID mismatch: expected {registry_id!r}, got {payload['registry_id']!r}")
    models = payload["models"]
    if not isinstance(models, list) or not models:
        raise ValueError(f"model registry {path} must contain at least one model")
    seen: set[str] = set()
    for item in models:
        model_required = [
            "model_key",
            "model_id",
            "revision",
            "family",
            "hidden_state_tensor_count",
            "default_layer_indices",
            "role",
        ]
        missing_model_fields = [key for key in model_required if key not in item]
        if missing_model_fields:
            raise ValueError(f"model registry {path} has invalid model entry: missing {missing_model_fields}")
        model_key = item["model_key"]
        if model_key in seen:
            raise ValueError(f"model registry {path} has duplicate model_key: {model_key}")
        seen.add(model_key)
        hidden_state_count = item["hidden_state_tensor_count"]
        layers = item["default_layer_indices"]
        if not isinstance(hidden_state_count, int) or hidden_state_count < 1:
            raise ValueError(f"model registry {path} has invalid hidden_state_tensor_count for {model_key}")
        if not isinstance(layers, list) or not layers:
            raise ValueError(f"model registry {path} has no default layers for {model_key}")
        if len(set(layers)) != len(layers) or layers != sorted(layers):
            raise ValueError(f"model registry {path} has non-unique or unsorted default layers for {model_key}")
        if any(not isinstance(layer, int) or layer < 0 or layer >= hidden_state_count for layer in layers):
            raise ValueError(f"model registry {path} has out-of-range default layers for {model_key}")
        access = item.get("access", "public")
        if access not in ALLOWED_MODEL_ACCESS:
            raise ValueError(f"model registry {path} has unsupported access for {model_key}: {access!r}")
        interface = item.get("interface", "causal_lm")
        if interface not in ALLOWED_MODEL_INTERFACES:
            raise ValueError(f"model registry {path} has unsupported interface for {model_key}: {interface!r}")
        runner = item.get("runner", "auto_model_for_causal_lm")
        if runner not in ALLOWED_MODEL_RUNNERS:
            raise ValueError(f"model registry {path} has unsupported runner for {model_key}: {runner!r}")
        execution_tier = item.get("execution_tier", "small_smoke")
        if execution_tier not in ALLOWED_EXECUTION_TIERS:
            raise ValueError(
                f"model registry {path} has unsupported execution_tier for {model_key}: {execution_tier!r}"
            )
        if not isinstance(item.get("requires_auth", False), bool):
            raise ValueError(f"model registry {path} has non-boolean requires_auth for {model_key}")
        runtime_notes = item.get("runtime_notes", [])
        if not isinstance(runtime_notes, list) or any(not isinstance(note, str) or not note for note in runtime_notes):
            raise ValueError(f"model registry {path} has invalid runtime_notes for {model_key}")
