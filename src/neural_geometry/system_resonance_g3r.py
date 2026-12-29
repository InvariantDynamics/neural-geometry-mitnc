from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from neural_geometry.cyclic_sno_metric_bridge import (
    distance_error_proxy,
    separation_quality,
)
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.smoke_gpt2 import (
    aggregate_prompt_vectors,
    assert_path_outside_repo,
    model_cache_snapshot_path,
    select_final_non_padding_token,
    summarize_pairwise_distances,
)
from neural_geometry.sno_metric_adapter import build_model_facing_metric_adapter


PROTOCOL_SCHEMA_VERSION = "neural-prospective-dry-run-protocol.v0.1"
PACKAGE_SCHEMA_VERSION = "sno.system_resonance_g3r_package.v0.1"
ASSIGNMENT_SCHEMA_VERSION = "sno.system_resonance_split_assignment_lock.v0.1"
PROVENANCE_SCHEMA_VERSION = "sno.system_resonance_provenance.v0.1"
MANIFEST_SCHEMA_VERSION = "sno.system_resonance_g3r_package_manifest.v0.1"
VALIDATION_SCHEMA_VERSION = "sno.system_resonance_g3r_package_validation.v0.1"

PACKAGE_PATHS = {
    "assignment_lock": "assignment_lock.json",
    "observer_records": "observer/observer_records.jsonl",
    "observer_tensors": "observer/observer_tensors.safetensors",
    "target_records": "target/target_records.jsonl",
    "replay_records": "baseline_private/replay_records.jsonl",
    "replay_tensors": "baseline_private/replay_tensors.safetensors",
    "cost_ledger": "cost/cost_ledger.json",
    "provenance": "provenance.json",
    "telemetry": "operations/telemetry.json",
}

TOP_LEVEL_PROTOCOL_KEYS = {
    "schema_version",
    "protocol_id",
    "contract_status",
    "evidence_stage",
    "claim_classification",
    "source_query_contract",
    "producer_binding",
    "dry_run_boundary",
    "split_assignment_contract",
    "observer_record_contract",
    "target_record_contract",
    "baseline_replay_contract",
    "cost_contract",
    "provenance_contract",
    "operations_contract",
    "gate_policy",
    "claims_not_supported",
    "stop_conditions",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_json_atomic_new(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refuse to overwrite existing JSON output: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.partial-",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError as error:
            raise FileExistsError(
                f"refuse to overwrite existing JSON output: {path}"
            ) from error
    finally:
        temporary_path.unlink(missing_ok=True)


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"expected JSON object at {path}:{line_number}")
        rows.append(payload)
    return rows


def require_exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    missing = expected - set(value)
    extra = set(value) - expected
    if missing or extra:
        raise ValueError(f"{label} keys mismatch: missing={sorted(missing)}, extra={sorted(extra)}")


def require_nonempty_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a trimmed non-empty string")
    return value


def require_sha256(value: Any, label: str) -> str:
    text = require_nonempty_text(value, label)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return text


def validate_protocol(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path | None = None,
    consumer_repo_root: Path | None = None,
) -> dict[str, Any]:
    require_exact_keys(protocol, TOP_LEVEL_PROTOCOL_KEYS, "G3R protocol")
    if protocol["schema_version"] != PROTOCOL_SCHEMA_VERSION:
        raise ValueError("unsupported G3R protocol schema")
    if protocol["contract_status"] != "frozen_before_dry_run_generation":
        raise ValueError("G3R protocol must be frozen before dry-run generation")
    if protocol["evidence_stage"] != "E1":
        raise ValueError("G3R evidence stage must remain E1")
    if protocol["claim_classification"] != "producer_conformance_only_not_reducibility_evidence":
        raise ValueError("G3R claim classification is invalid")

    source = protocol["source_query_contract"]
    if not isinstance(source, Mapping):
        raise ValueError("source_query_contract must be an object")
    require_exact_keys(source, {"path", "sha256", "contract_id"}, "source_query_contract")
    require_sha256(source["sha256"], "source_query_contract.sha256")
    if protocol_path is not None and consumer_repo_root is not None:
        source_path = (consumer_repo_root / require_nonempty_text(source["path"], "source query path")).resolve()
        try:
            source_path.relative_to(consumer_repo_root.resolve())
        except ValueError as error:
            raise ValueError("source query path escapes consumer repository") from error
        if sha256_file(source_path) != source["sha256"]:
            raise ValueError("source query contract hash drift")
        source_payload = load_json(source_path)
        if source_payload.get("contract_id") != source["contract_id"]:
            raise ValueError("source query contract ID mismatch")

    producer = protocol["producer_binding"]
    if not isinstance(producer, Mapping):
        raise ValueError("producer_binding must be an object")
    expected_layers = (
        producer.get("source_layer_index"),
        producer.get("target_layer_index"),
        producer.get("replay_start_layer_exclusive"),
        producer.get("replay_end_layer_inclusive"),
    )
    if expected_layers != (12, 24, 12, 24):
        raise ValueError("G3R must preserve the frozen layer-12-to-layer-24 boundary")
    if producer.get("model_key") != "pythia410m" or producer.get("token_position") != "final_token":
        raise ValueError("G3R producer identity or observer frame drifted")

    boundary = protocol["dry_run_boundary"]
    if not isinstance(boundary, Mapping):
        raise ValueError("dry_run_boundary must be an object")
    groups = boundary.get("groups")
    if not isinstance(groups, list) or len(groups) < 2:
        raise ValueError("G3R requires at least one positive and one control schema probe")
    group_ids: list[str] = []
    prompt_set_ids: list[str] = []
    for index, group in enumerate(groups):
        if not isinstance(group, Mapping):
            raise ValueError(f"dry-run group {index} must be an object")
        require_exact_keys(group, {"group_id", "prompt_set_id", "control_role"}, f"dry-run group {index}")
        group_ids.append(require_nonempty_text(group["group_id"], f"group {index} ID"))
        prompt_set_ids.append(require_nonempty_text(group["prompt_set_id"], f"group {index} prompt set"))
    if len(group_ids) != len(set(group_ids)) or len(prompt_set_ids) != len(set(prompt_set_ids)):
        raise ValueError("G3R dry-run groups and prompt sets must be unique")
    for field in (
        "permanently_excluded_from_shortcut_training",
        "permanently_excluded_from_shortcut_calibration",
        "permanently_excluded_from_primary_evaluation",
        "permanently_excluded_from_replication",
    ):
        if boundary.get(field) is not True:
            raise ValueError(f"G3R boundary must set {field}=true")
    for field in (
        "primary_or_replication_generation_authorized",
        "shortcut_training_authorized",
        "scientific_gating_authorized",
    ):
        if boundary.get(field) is not False:
            raise ValueError(f"G3R boundary must set {field}=false")

    split = protocol["split_assignment_contract"]
    if not isinstance(split, Mapping) or split.get("assignment_locked_before_model_load") is not True:
        raise ValueError("G3R split assignment must be locked before model load")
    ranges = split.get("prospective_ranges")
    if not isinstance(ranges, list) or [(item.get("lower_inclusive"), item.get("upper_exclusive")) for item in ranges] != [
        (0, 60),
        (60, 75),
        (75, 90),
        (90, 100),
    ]:
        raise ValueError("G3R split ranges drifted from G2")

    target = protocol["target_record_contract"]
    if not isinstance(target, Mapping):
        raise ValueError("target_record_contract must be an object")
    metric_order = target.get("metric_family_order")
    expected_metric_order = [
        "projection_shadow",
        "structural_observability",
        "local_geometry_distortion",
        "observer_metric_error",
    ]
    if metric_order != expected_metric_order:
        raise ValueError("G3R target metric order drifted from G2")
    mapping = target.get("component_mapping")
    if not isinstance(mapping, list) or [item.get("canonical_metric_id") for item in mapping] != ["PS", "SO", "LGD", "PSE"]:
        raise ValueError("G3R canonical-v0 metric component mapping is invalid")
    if target.get("formal_v1_or_domain_validity_claim_authorized") is not False:
        raise ValueError("G3R cannot authorize formal-v1 or domain-validity claims")

    replay = protocol["baseline_replay_contract"]
    if not isinstance(replay, Mapping):
        raise ValueError("baseline_replay_contract must be an object")
    for tolerance_name in (
        "state_max_absolute_error_tolerance",
        "ordered_metric_vector_max_absolute_error_tolerance",
    ):
        tolerance = replay.get(tolerance_name)
        if isinstance(tolerance, bool) or not isinstance(tolerance, int | float) or not 0 < float(tolerance) <= 0.0001:
            raise ValueError(f"invalid or weakened replay tolerance: {tolerance_name}")
    if replay.get("target_fields_available_to_shortcut") is not False:
        raise ValueError("target fields must remain unavailable to the shortcut")
    if replay.get("baseline_private_fields_available_to_shortcut") is not False:
        raise ValueError("baseline-private fields must remain unavailable to the shortcut")

    required_checks = protocol["gate_policy"].get("required_checks")
    if not isinstance(required_checks, list) or len(required_checks) != len(set(required_checks)) or len(required_checks) < 10:
        raise ValueError("G3R required check inventory is invalid")
    return {
        "schema_version": "sno.system_resonance_g3r_protocol_validation.v0.1",
        "valid": True,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha256_file(protocol_path) if protocol_path is not None else canonical_json_sha256(protocol),
        "group_ids": group_ids,
        "prompt_set_ids": prompt_set_ids,
        "metric_family_order": expected_metric_order,
        "required_checks": list(required_checks),
        "claim_classification": protocol["claim_classification"],
    }


def prospective_split_assignment(group_id: str, split_contract: Mapping[str, Any]) -> dict[str, Any]:
    salt = require_nonempty_text(split_contract.get("split_salt"), "split salt")
    digest = hashlib.sha256(f"{salt}:{group_id}".encode("utf-8")).hexdigest()
    bucket = int(digest, 16) % 100
    ranges = split_contract.get("prospective_ranges")
    if not isinstance(ranges, list):
        raise ValueError("prospective_ranges must be an array")
    for item in ranges:
        lower = item.get("lower_inclusive")
        upper = item.get("upper_exclusive")
        if isinstance(lower, int) and isinstance(upper, int) and lower <= bucket < upper:
            return {
                "group_id": group_id,
                "sha256": digest,
                "bucket": bucket,
                "computed_prospective_split_role": item["role"],
                "disposition": "permanently_excluded_g3r_schema_probe",
            }
    raise ValueError(f"no split range covers bucket {bucket}")


def ordered_target_metric_vector(
    *,
    full_sequence_state: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_set: PromptSet,
    protocol: Mapping[str, Any],
) -> tuple[list[float], dict[str, Any]]:
    summary = summarize_pairwise_distances(
        (full_sequence_state,),
        [0],
        prompt_set,
        attention_mask,
    )[0]
    neighbor = float(summary["structure_neighbor_cosine_distance_mean"])
    non_neighbor = float(summary["non_neighbor_cosine_distance_mean"])
    error_proxy = distance_error_proxy(neighbor_mean=neighbor, non_neighbor_mean=non_neighbor)
    quality = separation_quality(neighbor_mean=neighbor, non_neighbor_mean=non_neighbor)
    adapter = build_model_facing_metric_adapter(
        source={
            "source_report_id": f"g3r-dry-run:{prompt_set.prompt_set_id}",
            "source_schema_version": "sno.system_resonance_g3r_metric_source.v0.1",
            "metric_bundle_artifact_ref": {
                "manifest_id": f"g3r-dry-run:{prompt_set.prompt_set_id}",
                "artifact_uri": "external-dry-run-package://target/target_records.jsonl",
                "sha256": "0" * 64,
                "storage_class": "metadata_only_fixture",
            },
        },
        observer_frame={
            "system": protocol["producer_binding"]["model_key"],
            "state": "layer24_final_token_cluster_state",
            "projection": f"g3r_prompt_set:{prompt_set.prompt_set_id}",
            "metric": "cosine_distance",
            "density_measure": "prompt_set_distance_unit_summary",
            "intervention_family": "none",
        },
        distance_summary={
            "projection_shadow_error": error_proxy,
            "scale_fit": 1.0,
            "max_projection_relative_error": error_proxy,
            "distance_correlation": quality,
            "local_geodesic_distortion": error_proxy,
        },
        topology_summary={
            "preserved": quality > 0.0,
            "adapter": "cyclic_aggregate_neighbor_separation_proxy_v0",
        },
    )
    metrics = adapter["canonical_metrics"]["metrics"]
    mapping = protocol["target_record_contract"]["component_mapping"]
    vector = [float(metrics[item["canonical_metric_id"]]["value"]) for item in mapping]
    if len(vector) != 4 or any(not math.isfinite(value) for value in vector):
        raise ValueError("ordered target vector must contain four finite values")
    return vector, {
        "metric_adapter_schema_version": adapter["schema_version"],
        "metric_namespace": adapter["canonical_metrics"]["metric_namespace"],
        "metric_family_order": list(protocol["target_record_contract"]["metric_family_order"]),
        "canonical_metric_ids": [item["canonical_metric_id"] for item in mapping],
        "distance_summary": {
            "pair_count": summary["pair_count"],
            "distance_unit_count": summary["distance_unit_count"],
            "structure_neighbor_pair_count": summary["structure_neighbor_pair_count"],
            "non_neighbor_pair_count": summary["non_neighbor_pair_count"],
            "structure_neighbor_cosine_distance_mean": neighbor,
            "non_neighbor_cosine_distance_mean": non_neighbor,
        },
        "claim_classification": "g3r_metric_adapter_instrumentation_only_not_metric_validity",
    }


def direct_replay_layer12_to24(
    *,
    model: Any,
    layer12_state: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    causal_mask = create_causal_mask(
        config=model.config,
        inputs_embeds=layer12_state,
        attention_mask=attention_mask,
        past_key_values=None,
        position_ids=position_ids,
    )
    position_embeddings = model.gpt_neox.rotary_emb(layer12_state, position_ids=position_ids)
    replay = layer12_state
    for layer in model.gpt_neox.layers[12:24]:
        replay = layer(
            replay,
            attention_mask=causal_mask,
            position_ids=position_ids,
            use_cache=False,
            position_embeddings=position_embeddings,
        )
    return model.gpt_neox.final_layer_norm(replay)


def tensor_ref(path: str, key: str, tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "artifact_relative_path": path,
        "tensor_key": key,
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "shape": list(tensor.shape),
    }


def _git(repo_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def provenance_record(
    *,
    repo_root: Path,
    protocol_path: Path,
    protocol_sha256: str,
    assignment_sha256: str,
    unique_run_manifest_id: str,
    prompt_sets: Sequence[PromptSet],
    device: str,
) -> dict[str, Any]:
    status = _git(repo_root, "status", "--porcelain=v1", "--untracked-files=all")
    source_paths = [
        Path("src/neural_geometry/system_resonance_g3r.py"),
        Path("src/neural_geometry/cyclic_sno_metric_bridge.py"),
        Path("src/neural_geometry/prompt_sets.py"),
        Path("src/neural_geometry/smoke_gpt2.py"),
        Path("src/neural_geometry/sno_metric_adapter.py"),
        Path("src/neural_geometry/sno_metrics.py"),
        Path("pyproject.toml"),
        Path("uv.lock"),
        *[prompt_set.path.resolve().relative_to(repo_root.resolve()) for prompt_set in prompt_sets],
    ]
    source_hashes = {
        path.as_posix(): sha256_file(repo_root / path)
        for path in sorted(set(source_paths), key=lambda item: item.as_posix())
    }
    try:
        remote = _git(repo_root, "remote", "get-url", "origin")
    except subprocess.CalledProcessError:
        remote = "unavailable"
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_unit = "bytes" if platform.system() == "Darwin" else "kibibytes"
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "created_at": utc_now(),
        "origin_commit": _git(repo_root, "rev-parse", "HEAD"),
        "origin_remote": remote,
        "runtime_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "safetensors": importlib.metadata.version("safetensors"),
            "neural_geometry": importlib.metadata.version("neural-geometry"),
        },
        "lockfile_hash": sha256_file(repo_root / "uv.lock"),
        "hardware_identity": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "device": device,
            "mps_available": torch.backends.mps.is_available(),
            "peak_rss_at_provenance": peak_rss,
            "peak_rss_unit": peak_rss_unit,
        },
        "worktree_state": {
            "dirty": bool(status),
            "changed_path_count": len(status.splitlines()) if status else 0,
            "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
        },
        "producer_source_file_hashes": source_hashes,
        "unique_run_manifest_id": unique_run_manifest_id,
        "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": protocol_sha256,
        "pre_generation_split_assignment_sha256": assignment_sha256,
        "prompt_text_persisted": False,
        "raw_model_outputs_in_git": False,
        "claim_classification": "producer_provenance_not_reducibility_evidence",
    }


def _peak_rss() -> tuple[int, str]:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value, "bytes" if platform.system() == "Darwin" else "kibibytes"


def _phase_seconds(started: float) -> float:
    return max(time.perf_counter() - started, 1e-9)


def _model_parameter_count(model: Any) -> int:
    parameters = list(model.gpt_neox.layers[12:24].parameters())
    parameters.extend(model.gpt_neox.final_layer_norm.parameters())
    return sum(parameter.numel() for parameter in parameters)


def _cost_entries(
    *,
    group_id: str,
    prompt_count: int,
    active_token_count: int,
    hidden_width: int,
    pair_count: int,
    baseline_parameter_count: int,
) -> list[dict[str, Any]]:
    baseline_execution = 2 * baseline_parameter_count * active_token_count
    verification = pair_count * hidden_width * 12
    frame_construction = prompt_count * hidden_width
    return [
        {
            "group_id": group_id,
            "path": "baseline",
            "component": "baseline_execution",
            "flop_estimate": baseline_execution,
            "query_count": 1,
            "amortization_role": "per_query",
            "executed": True,
            "estimation_formula": "2 * replay_parameter_count * active_token_count",
            "reason": "direct replay executed for the dry-run group",
        },
        {
            "group_id": group_id,
            "path": "baseline",
            "component": "baseline_verification",
            "flop_estimate": verification,
            "query_count": 1,
            "amortization_role": "per_query",
            "executed": True,
            "estimation_formula": "pair_count * hidden_width * 12",
            "reason": "ordered target-vector verification executed",
        },
        {
            "group_id": group_id,
            "path": "shortcut",
            "component": "shortcut_frame_construction",
            "flop_estimate": frame_construction,
            "query_count": 1,
            "amortization_role": "per_query",
            "executed": True,
            "estimation_formula": "prompt_count * hidden_width",
            "reason": "observer frame extraction executed without shortcut training",
        },
        {
            "group_id": group_id,
            "path": "shortcut",
            "component": "shortcut_training",
            "flop_estimate": 0,
            "query_count": 1,
            "amortization_role": "not_executed_dry_run",
            "executed": False,
            "estimation_formula": "0 because shortcut training is forbidden in G3R",
            "reason": "G4 must freeze the selected shortcut family and training-cost formula",
        },
        {
            "group_id": group_id,
            "path": "shortcut",
            "component": "shortcut_inference",
            "flop_estimate": 0,
            "query_count": 1,
            "amortization_role": "not_executed_dry_run",
            "executed": False,
            "estimation_formula": "0 because no shortcut exists in G3R",
            "reason": "G4 must freeze the selected shortcut inference-cost formula",
        },
        {
            "group_id": group_id,
            "path": "shortcut",
            "component": "shortcut_verification",
            "flop_estimate": 0,
            "query_count": 1,
            "amortization_role": "not_executed_dry_run",
            "executed": False,
            "estimation_formula": "0 because no shortcut output exists in G3R",
            "reason": "G4 must freeze shortcut verification against the same target vector",
        },
    ]


def _artifact_hashes(package_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        role: {
            "path": relative_path,
            "sha256": sha256_file(package_dir / relative_path),
            "size_bytes": (package_dir / relative_path).stat().st_size,
        }
        for role, relative_path in PACKAGE_PATHS.items()
    }


def _tensor_metadata(path: Path) -> dict[str, dict[str, Any]]:
    with safe_open(path, framework="pt", device="cpu") as handle:
        return {
            key: {
                "shape": list(handle.get_tensor(key).shape),
                "dtype": str(handle.get_tensor(key).dtype).removeprefix("torch."),
            }
            for key in handle.keys()
        }


def _walk_keys(value: Any, prefix: str = "") -> list[str]:
    keys: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            keys.append(path)
            keys.extend(_walk_keys(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            keys.extend(_walk_keys(item, f"{prefix}[{index}]"))
    return keys


def _check(check_id: str, passed: bool, evidence: Any) -> dict[str, Any]:
    return {"check_id": check_id, "status": "pass" if passed else "fail", "evidence": evidence}


def package_symlinks(package_dir: Path) -> list[str]:
    symlinks: list[str] = []
    for root, directory_names, file_names in os.walk(package_dir, followlinks=False):
        root_path = Path(root)
        for name in (*directory_names, *file_names):
            candidate = root_path / name
            if candidate.is_symlink():
                symlinks.append(candidate.relative_to(package_dir).as_posix())
    return sorted(symlinks)


def validate_package(
    *,
    package_dir: Path,
    protocol: Mapping[str, Any],
    protocol_path: Path,
    consumer_repo_root: Path,
    producer_repo_root: Path,
) -> dict[str, Any]:
    package_dir = package_dir.resolve()
    symlinks = package_symlinks(package_dir)
    if symlinks:
        raise ValueError(
            "G3R package contains symlinks and was rejected before content read: "
            + ", ".join(symlinks)
        )
    protocol_validation = validate_protocol(
        protocol,
        protocol_path=protocol_path,
        consumer_repo_root=consumer_repo_root,
    )
    manifest_path = package_dir / "package_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("G3R package is missing package_manifest.json")
    manifest = load_json(manifest_path)
    expected_files = set(PACKAGE_PATHS.values()) | {"package_manifest.json"}
    observed_files = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    checks: list[dict[str, Any]] = []

    checks.append(
        _check(
            "protocol-binding",
            manifest.get("protocol_id") == protocol["protocol_id"]
            and manifest.get("protocol_sha256") == protocol_validation["protocol_sha256"],
            {
                "expected_protocol_id": protocol["protocol_id"],
                "observed_protocol_id": manifest.get("protocol_id"),
                "expected_protocol_sha256": protocol_validation["protocol_sha256"],
                "observed_protocol_sha256": manifest.get("protocol_sha256"),
            },
        )
    )
    artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), Mapping) else {}
    artifact_hashes_valid = set(artifacts) == set(PACKAGE_PATHS)
    if artifact_hashes_valid:
        for role, item in artifacts.items():
            expected_path = PACKAGE_PATHS[role]
            if not isinstance(item, Mapping) or item.get("path") != expected_path:
                artifact_hashes_valid = False
                break
            path = package_dir / expected_path
            if not path.is_file() or item.get("sha256") != sha256_file(path) or item.get("size_bytes") != path.stat().st_size:
                artifact_hashes_valid = False
                break
    manifest_is_last = all(manifest_path.stat().st_mtime_ns >= (package_dir / path).stat().st_mtime_ns for path in PACKAGE_PATHS.values())
    checks.append(
        _check(
            "exact-complete-package",
            manifest.get("schema_version") == MANIFEST_SCHEMA_VERSION
            and manifest.get("package_schema_version") == PACKAGE_SCHEMA_VERSION
            and manifest.get("complete") is True
            and observed_files == expected_files
            and not symlinks
            and artifact_hashes_valid
            and manifest_is_last,
            {
                "expected_files": sorted(expected_files),
                "observed_files": sorted(observed_files),
                "symlinks": symlinks,
                "artifact_hashes_valid": artifact_hashes_valid,
                "manifest_written_last": manifest_is_last,
            },
        )
    )

    assignment = load_json(package_dir / PACKAGE_PATHS["assignment_lock"])
    assignments = assignment.get("assignments") if isinstance(assignment.get("assignments"), list) else []
    expected_group_ids = protocol_validation["group_ids"]
    assignment_by_group = {
        item.get("group_id"): item
        for item in assignments
        if isinstance(item, Mapping) and isinstance(item.get("group_id"), str)
    }
    assignments_recomputed = all(
        assignment_by_group.get(group_id) == prospective_split_assignment(group_id, protocol["split_assignment_contract"])
        for group_id in expected_group_ids
    )
    checks.append(
        _check(
            "pre-generation-split-lock",
            assignment.get("schema_version") == ASSIGNMENT_SCHEMA_VERSION
            and assignment.get("locked_before_model_load") is True
            and list(assignment_by_group) == expected_group_ids
            and assignments_recomputed
            and manifest.get("model_load_started_at") > assignment.get("created_at", ""),
            {
                "assignment_group_ids": list(assignment_by_group),
                "assignments_recomputed": assignments_recomputed,
                "assignment_created_at": assignment.get("created_at"),
                "model_load_started_at": manifest.get("model_load_started_at"),
            },
        )
    )
    checks.append(
        _check(
            "dry-run-permanent-exclusion",
            assignment.get("permanently_excluded_from_all_prospective_roles") is True
            and all(item.get("disposition") == "permanently_excluded_g3r_schema_probe" for item in assignment_by_group.values()),
            {"dispositions": {key: value.get("disposition") for key, value in assignment_by_group.items()}},
        )
    )

    observers = load_jsonl(package_dir / PACKAGE_PATHS["observer_records"])
    targets = load_jsonl(package_dir / PACKAGE_PATHS["target_records"])
    replays = load_jsonl(package_dir / PACKAGE_PATHS["replay_records"])
    observer_by_group = {row.get("group_id"): row for row in observers}
    target_by_group = {row.get("group_id"): row for row in targets}
    replay_by_group = {row.get("group_id"): row for row in replays}
    linkage_passed = (
        len(observer_by_group) == len(observers)
        and len(target_by_group) == len(targets)
        and len(replay_by_group) == len(replays)
        and list(observer_by_group) == expected_group_ids
        and list(target_by_group) == expected_group_ids
        and list(replay_by_group) == expected_group_ids
    )
    checks.append(
        _check(
            "stable-group-linkage",
            linkage_passed,
            {
                "observer_group_ids": list(observer_by_group),
                "target_group_ids": list(target_by_group),
                "replay_group_ids": list(replay_by_group),
            },
        )
    )

    observer_metadata = _tensor_metadata(package_dir / PACKAGE_PATHS["observer_tensors"])
    prohibited_patterns = [text.lower() for text in protocol["observer_record_contract"]["prohibited_field_patterns"]]
    prohibited_observer_keys = [
        key
        for row in observers
        for key in _walk_keys(row)
        if any(pattern in key.lower() for pattern in prohibited_patterns)
    ]
    observer_tensors_valid = True
    for group_id, row in observer_by_group.items():
        for field in ("layer12_cluster_hidden_states", "attention_mask", "position_ids"):
            ref = row.get(field)
            if not isinstance(ref, Mapping) or ref.get("artifact_relative_path") != PACKAGE_PATHS["observer_tensors"]:
                observer_tensors_valid = False
                continue
            meta = observer_metadata.get(ref.get("tensor_key"))
            if meta is None or meta.get("shape") != ref.get("shape") or meta.get("dtype") != ref.get("dtype"):
                observer_tensors_valid = False
        mapping = row.get("group_to_tensor_row_mapping")
        prompt_ids = row.get("member_prompt_ids")
        if not isinstance(mapping, list) or not isinstance(prompt_ids, list):
            observer_tensors_valid = False
        elif [item.get("prompt_id") for item in mapping if isinstance(item, Mapping)] != prompt_ids:
            observer_tensors_valid = False
        if row.get("computed_prospective_split_role") != assignment_by_group.get(group_id, {}).get("computed_prospective_split_role"):
            observer_tensors_valid = False
    checks.append(
        _check(
            "observer-record-conformance",
            observer_tensors_valid
            and not prohibited_observer_keys
            and all(row.get("schema_version") == protocol["observer_record_contract"]["record_schema_version"] for row in observers)
            and all(row.get("prompt_text_persisted") is False for row in observers),
            {
                "observer_tensor_keys": sorted(observer_metadata),
                "prohibited_observer_keys": prohibited_observer_keys,
            },
        )
    )

    metric_order = protocol["target_record_contract"]["metric_family_order"]
    target_vectors_valid = True
    for row in targets:
        vector = row.get("layer24_ordered_four_metric_vector")
        if (
            row.get("schema_version") != protocol["target_record_contract"]["record_schema_version"]
            or row.get("metric_family_order") != metric_order
            or not isinstance(vector, list)
            or len(vector) != 4
            or any(isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)) for value in vector)
        ):
            target_vectors_valid = False
    checks.append(
        _check(
            "target-vector-conformance",
            target_vectors_valid,
            {"target_count": len(targets), "metric_family_order": metric_order},
        )
    )
    marker = protocol["target_record_contract"]["independent_generation_marker"]
    checks.append(
        _check(
            "independent-target-generation",
            all(row.get("independent_target_generation_marker") == marker and row.get("generated_before_direct_replay") is True for row in targets),
            {"required_marker": marker},
        )
    )

    replay_metadata = _tensor_metadata(package_dir / PACKAGE_PATHS["replay_tensors"])
    replay_private_valid = all(
        row.get("schema_version") == protocol["baseline_replay_contract"]["record_schema_version"]
        and row.get("shortcut_access_authorized") is False
        and row.get("artifact_relative_path") == PACKAGE_PATHS["replay_tensors"]
        for row in replays
    )
    checks.append(
        _check(
            "baseline-private-boundary",
            replay_private_valid
            and all("layer24" not in key.lower() and "full_sequence" not in key.lower() for key in observer_metadata)
            and any("layer24_target" in key for key in replay_metadata),
            {
                "observer_tensor_keys": sorted(observer_metadata),
                "baseline_private_tensor_keys": sorted(replay_metadata),
            },
        )
    )
    state_tolerance = float(protocol["baseline_replay_contract"]["state_max_absolute_error_tolerance"])
    vector_tolerance = float(protocol["baseline_replay_contract"]["ordered_metric_vector_max_absolute_error_tolerance"])
    replay_fidelity_passed = all(
        isinstance(row.get("state_max_absolute_error"), int | float)
        and not isinstance(row.get("state_max_absolute_error"), bool)
        and float(row["state_max_absolute_error"]) <= state_tolerance
        and isinstance(row.get("ordered_metric_vector_max_absolute_error"), int | float)
        and not isinstance(row.get("ordered_metric_vector_max_absolute_error"), bool)
        and float(row["ordered_metric_vector_max_absolute_error"]) <= vector_tolerance
        and row.get("fidelity_passed") is True
        for row in replays
    )
    checks.append(
        _check(
            "direct-replay-fidelity",
            replay_fidelity_passed,
            {
                "state_tolerance": state_tolerance,
                "vector_tolerance": vector_tolerance,
                "group_errors": {
                    row["group_id"]: {
                        "state_max_absolute_error": row.get("state_max_absolute_error"),
                        "ordered_metric_vector_max_absolute_error": row.get("ordered_metric_vector_max_absolute_error"),
                    }
                    for row in replays
                },
            },
        )
    )

    ledger = load_json(package_dir / PACKAGE_PATHS["cost_ledger"])
    entries = ledger.get("entries") if isinstance(ledger.get("entries"), list) else []
    expected_components = set(protocol["cost_contract"]["required_components"])
    component_sets = {
        group_id: {entry.get("component") for entry in entries if isinstance(entry, Mapping) and entry.get("group_id") == group_id}
        for group_id in expected_group_ids
    }
    cost_valid = (
        ledger.get("schema_version") == protocol["cost_contract"]["ledger_schema_version"]
        and ledger.get("estimator_version") == protocol["cost_contract"]["estimator_version"]
        and all(components == expected_components for components in component_sets.values())
        and len(entries) == len(expected_group_ids) * len(expected_components)
    )
    for entry in entries:
        if not isinstance(entry, Mapping):
            cost_valid = False
            continue
        estimate = entry.get("flop_estimate")
        if isinstance(estimate, bool) or not isinstance(estimate, int) or estimate < 0 or entry.get("query_count") != 1:
            cost_valid = False
        if entry.get("executed") is False and (estimate != 0 or not entry.get("reason")):
            cost_valid = False
    checks.append(
        _check(
            "cost-ledger-completeness",
            cost_valid,
            {"component_sets": {key: sorted(value) for key, value in component_sets.items()}, "entry_count": len(entries)},
        )
    )

    provenance = load_json(package_dir / PACKAGE_PATHS["provenance"])
    required_provenance = set(protocol["provenance_contract"]["required_fields"])
    source_hashes = provenance.get("producer_source_file_hashes") if isinstance(provenance.get("producer_source_file_hashes"), Mapping) else {}
    source_hashes_valid = bool(source_hashes)
    for relative_path, digest in source_hashes.items():
        path = producer_repo_root / str(relative_path)
        if not path.is_file() or digest != sha256_file(path):
            source_hashes_valid = False
    worktree = provenance.get("worktree_state") if isinstance(provenance.get("worktree_state"), Mapping) else {}
    provenance_valid = (
        provenance.get("schema_version") == PROVENANCE_SCHEMA_VERSION
        and required_provenance <= set(provenance)
        and provenance.get("protocol_sha256") == protocol_validation["protocol_sha256"]
        and provenance.get("pre_generation_split_assignment_sha256") == sha256_file(package_dir / PACKAGE_PATHS["assignment_lock"])
        and provenance.get("unique_run_manifest_id") == manifest.get("unique_run_manifest_id")
        and source_hashes_valid
        and (worktree.get("dirty") is False or bool(worktree.get("status_sha256")))
    )
    checks.append(
        _check(
            "provenance-completeness",
            provenance_valid,
            {
                "origin_commit": provenance.get("origin_commit"),
                "worktree_state": worktree,
                "source_hash_count": len(source_hashes),
                "source_hashes_valid": source_hashes_valid,
            },
        )
    )

    telemetry = load_json(package_dir / PACKAGE_PATHS["telemetry"])
    phase_seconds = telemetry.get("phase_seconds") if isinstance(telemetry.get("phase_seconds"), Mapping) else {}
    required_phases = set(protocol["operations_contract"]["required_phase_timings"])
    resources = telemetry.get("resources") if isinstance(telemetry.get("resources"), Mapping) else {}
    required_resources = set(protocol["operations_contract"]["resource_fields"])
    telemetry_valid = (
        telemetry.get("schema_version") == protocol["operations_contract"]["telemetry_schema_version"]
        and required_phases <= set(phase_seconds)
        and all(isinstance(value, int | float) and not isinstance(value, bool) and float(value) >= 0.0 for value in phase_seconds.values())
        and required_resources <= set(resources)
        and telemetry.get("raw_prompts_persisted") is False
        and telemetry.get("raw_model_outputs_in_telemetry") is False
    )
    checks.append(
        _check(
            "operation-telemetry-completeness",
            telemetry_valid,
            {"phase_names": sorted(phase_seconds), "resource_fields": sorted(resources)},
        )
    )

    leaked_observer_keys = prohibited_observer_keys
    observer_tensor_leaks = [
        key for key in observer_metadata if any(pattern in key.lower() for pattern in prohibited_patterns)
    ]
    checks.append(
        _check(
            "target-and-future-statistic-leakage-rejection",
            not leaked_observer_keys and not observer_tensor_leaks,
            {"record_key_leaks": leaked_observer_keys, "tensor_key_leaks": observer_tensor_leaks},
        )
    )

    required_check_ids = protocol["gate_policy"]["required_checks"]
    check_by_id = {item["check_id"]: item for item in checks}
    missing_checks = sorted(set(required_check_ids) - set(check_by_id))
    required_failures = [
        check_id
        for check_id in required_check_ids
        if check_id not in check_by_id or check_by_id[check_id]["status"] != "pass"
    ]
    warnings = [
        "dirty_worktree_with_complete_source_hashes"
        if worktree.get("dirty") is True and source_hashes_valid
        else None,
        "non_claim_bearing_dry_run_cost_estimates",
        "canonical_v0_metric_adapter_not_formal_v1_or_domain_validity",
    ]
    warnings = [warning for warning in warnings if warning is not None]
    valid = not missing_checks and not required_failures
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "protocol_id": protocol["protocol_id"],
        "package_dir": str(package_dir),
        "valid": valid,
        "status": protocol["gate_policy"]["pass_status"] if valid else protocol["gate_policy"]["fail_status"],
        "required_check_count": len(required_check_ids),
        "required_failure_count": len(required_failures),
        "required_failures": required_failures,
        "missing_checks": missing_checks,
        "checks": checks,
        "warnings": warnings,
        "group_count": len(expected_group_ids),
        "claim_classification": protocol["claim_classification"],
        "claims_not_supported": list(protocol["claims_not_supported"]),
        "next_stage": "G4_protocol_planning_only" if valid else "G3R_repair",
    }


def verify_replay_from_package(
    *,
    package_dir: Path,
    protocol: Mapping[str, Any],
    repo_root: Path,
    hf_hub_cache: Path,
    device: str,
) -> dict[str, Any]:
    producer = protocol["producer_binding"]
    snapshot = model_cache_snapshot_path(hf_hub_cache, producer["model_id"], producer["model_revision"])
    if not snapshot.is_dir():
        raise RuntimeError(f"expected downloaded model snapshot at {snapshot}")
    model: Any = AutoModelForCausalLM.from_pretrained(
        producer["model_id"],
        revision=producer["model_revision"],
        cache_dir=str(hf_hub_cache),
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    tensors = load_file(package_dir / PACKAGE_PATHS["replay_tensors"], device=device)
    target_by_group = {row["group_id"]: row for row in load_jsonl(package_dir / PACKAGE_PATHS["target_records"])}
    replay_by_group = {row["group_id"]: row for row in load_jsonl(package_dir / PACKAGE_PATHS["replay_records"])}
    group_results: list[dict[str, Any]] = []
    for group in protocol["dry_run_boundary"]["groups"]:
        group_id = group["group_id"]
        row = replay_by_group[group_id]
        tensor_keys = row["tensor_keys"]
        layer12 = tensors[tensor_keys["full_sequence_layer12_residual_state"]]
        target_state = tensors[tensor_keys["full_sequence_layer24_target_state"]]
        attention_mask = tensors[tensor_keys["attention_mask"]]
        position_ids = tensors[tensor_keys["position_ids"]]
        model_dtype = next(model.parameters()).dtype
        if layer12.dtype != model_dtype:
            layer12 = layer12.to(dtype=model_dtype)
        with torch.inference_mode():
            replay = direct_replay_layer12_to24(
                model=model,
                layer12_state=layer12,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        state_error = float(torch.max(torch.abs(replay - target_state)).detach().cpu())
        prompt_set = load_prompt_set(repo_root, group["prompt_set_id"])
        target_vector, _ = ordered_target_metric_vector(
            full_sequence_state=target_state,
            attention_mask=attention_mask,
            prompt_set=prompt_set,
            protocol=protocol,
        )
        replay_vector, _ = ordered_target_metric_vector(
            full_sequence_state=replay,
            attention_mask=attention_mask,
            prompt_set=prompt_set,
            protocol=protocol,
        )
        persisted_vector = target_by_group[group_id]["layer24_ordered_four_metric_vector"]
        vector_error = max(abs(left - right) for left, right in zip(target_vector, replay_vector, strict=True))
        persisted_error = max(abs(left - right) for left, right in zip(target_vector, persisted_vector, strict=True))
        passed = (
            state_error <= float(protocol["baseline_replay_contract"]["state_max_absolute_error_tolerance"])
            and vector_error <= float(protocol["baseline_replay_contract"]["ordered_metric_vector_max_absolute_error_tolerance"])
            and persisted_error <= 1e-12
        )
        group_results.append(
            {
                "group_id": group_id,
                "passed": passed,
                "state_max_absolute_error": state_error,
                "ordered_metric_vector_max_absolute_error": vector_error,
                "persisted_target_vector_max_absolute_error": persisted_error,
            }
        )
    return {
        "schema_version": "sno.system_resonance_g3r_replay_verification.v0.1",
        "valid": all(item["passed"] for item in group_results),
        "model_id": producer["model_id"],
        "model_revision": producer["model_revision"],
        "device": device,
        "group_results": group_results,
        "claim_classification": "direct_replay_instrument_verification_not_reducibility_evidence",
    }


def build_package(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    consumer_repo_root = Path(args.consumer_repo_root).resolve()
    protocol_path = Path(args.protocol).resolve()
    protocol = load_json(protocol_path)
    output_dir = Path(args.output_dir).resolve()
    hf_hub_cache = Path(args.hf_hub_cache).expanduser().resolve()
    assert_path_outside_repo(output_dir, repo_root)
    assert_path_outside_repo(hf_hub_cache, repo_root)
    if output_dir.exists():
        raise FileExistsError(f"refuse to overwrite existing G3R output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    phase_seconds: dict[str, float] = {}
    started = time.perf_counter()
    protocol_validation = validate_protocol(
        protocol,
        protocol_path=protocol_path,
        consumer_repo_root=consumer_repo_root,
    )
    phase_seconds["contract_validation"] = _phase_seconds(started)
    unique_run_manifest_id = f"g3r_dry_run_{uuid.uuid4().hex}"
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.partial-", dir=output_dir.parent))
    model: Any = None
    try:
        started = time.perf_counter()
        assignments = [
            prospective_split_assignment(group["group_id"], protocol["split_assignment_contract"])
            for group in protocol["dry_run_boundary"]["groups"]
        ]
        assignment_lock = {
            "schema_version": ASSIGNMENT_SCHEMA_VERSION,
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "locked_before_model_load": True,
            "assignment_algorithm": protocol["split_assignment_contract"]["algorithm"],
            "split_salt": protocol["split_assignment_contract"]["split_salt"],
            "assignments": assignments,
            "permanently_excluded_from_all_prospective_roles": True,
            "claim_classification": "dry_run_split_lock_not_prospective_data",
        }
        write_json(staging / PACKAGE_PATHS["assignment_lock"], assignment_lock)
        assignment_sha256 = sha256_file(staging / PACKAGE_PATHS["assignment_lock"])
        phase_seconds["split_lock"] = _phase_seconds(started)

        device = args.device
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("requested MPS device but MPS is unavailable")
        if device not in {"cpu", "mps"}:
            raise ValueError("G3R device must be cpu or mps")
        producer = protocol["producer_binding"]
        snapshot = model_cache_snapshot_path(hf_hub_cache, producer["model_id"], producer["model_revision"])
        if not snapshot.is_dir():
            raise RuntimeError(f"expected downloaded model snapshot at {snapshot}")
        model_load_started_at = utc_now()
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(
            producer["model_id"],
            revision=producer["model_revision"],
            cache_dir=str(hf_hub_cache),
            local_files_only=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            producer["model_id"],
            revision=producer["model_revision"],
            cache_dir=str(hf_hub_cache),
            local_files_only=True,
        )
        model.to(device)
        model.eval()
        phase_seconds["model_load"] = _phase_seconds(started)

        prompt_sets = [load_prompt_set(repo_root, group["prompt_set_id"]) for group in protocol["dry_run_boundary"]["groups"]]
        observer_rows: list[dict[str, Any]] = []
        target_rows: list[dict[str, Any]] = []
        replay_rows: list[dict[str, Any]] = []
        observer_tensors: dict[str, torch.Tensor] = {}
        replay_tensors: dict[str, torch.Tensor] = {}
        cost_entries: list[dict[str, Any]] = []
        baseline_parameter_count = _model_parameter_count(model)
        full_forward_seconds = 0.0
        direct_replay_seconds = 0.0

        for group_index, (group, assignment, prompt_set) in enumerate(
            zip(protocol["dry_run_boundary"]["groups"], assignments, prompt_sets, strict=True)
        ):
            group_id = group["group_id"]
            tensor_prefix = f"group_{group_index:03d}"
            encoded = tokenizer(prompt_set.prompt_texts, return_tensors="pt", padding=True)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            attention_mask = encoded["attention_mask"]
            position_ids = torch.arange(encoded["input_ids"].shape[1], device=device).unsqueeze(0)

            started = time.perf_counter()
            with torch.inference_mode():
                outputs = model(**encoded, output_hidden_states=True, use_cache=False)
            full_forward_seconds += _phase_seconds(started)
            layer12 = outputs.hidden_states[12].detach()
            layer24_target = outputs.hidden_states[24].detach()
            layer12_final = select_final_non_padding_token(layer12, attention_mask).detach().float()
            layer12_cluster = aggregate_prompt_vectors(layer12_final, prompt_set)
            target_vector, target_metadata = ordered_target_metric_vector(
                full_sequence_state=layer24_target,
                attention_mask=attention_mask,
                prompt_set=prompt_set,
                protocol=protocol,
            )
            target_rows.append(
                {
                    "schema_version": protocol["target_record_contract"]["record_schema_version"],
                    "group_id": group_id,
                    "prompt_set_id": prompt_set.prompt_set_id,
                    "metric_family_order": list(protocol["target_record_contract"]["metric_family_order"]),
                    "layer24_ordered_four_metric_vector": target_vector,
                    "metric_adapter": target_metadata,
                    "independent_target_generation_marker": protocol["target_record_contract"]["independent_generation_marker"],
                    "generated_before_direct_replay": True,
                    "shortcut_access_authorized": False,
                    "claim_classification": "dry_run_target_instrumentation_only_not_metric_validity",
                }
            )

            started = time.perf_counter()
            with torch.inference_mode():
                replay = direct_replay_layer12_to24(
                    model=model,
                    layer12_state=layer12,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
            direct_replay_seconds += _phase_seconds(started)
            replay_vector, _ = ordered_target_metric_vector(
                full_sequence_state=replay,
                attention_mask=attention_mask,
                prompt_set=prompt_set,
                protocol=protocol,
            )
            state_error = float(torch.max(torch.abs(replay - layer24_target)).detach().cpu())
            vector_error = max(abs(left - right) for left, right in zip(target_vector, replay_vector, strict=True))
            state_tolerance = float(protocol["baseline_replay_contract"]["state_max_absolute_error_tolerance"])
            vector_tolerance = float(protocol["baseline_replay_contract"]["ordered_metric_vector_max_absolute_error_tolerance"])

            observer_keys = {
                "layer12_cluster_hidden_states": f"{tensor_prefix}__layer12_cluster_hidden_states",
                "attention_mask": f"{tensor_prefix}__attention_mask",
                "position_ids": f"{tensor_prefix}__position_ids",
            }
            observer_tensors[observer_keys["layer12_cluster_hidden_states"]] = layer12_cluster.detach().float().cpu().contiguous()
            observer_tensors[observer_keys["attention_mask"]] = attention_mask.detach().cpu().contiguous()
            observer_tensors[observer_keys["position_ids"]] = position_ids.detach().cpu().contiguous()
            observer_rows.append(
                {
                    "schema_version": protocol["observer_record_contract"]["record_schema_version"],
                    "group_id": group_id,
                    "prompt_set_id": prompt_set.prompt_set_id,
                    "prompt_set_sha256": prompt_set.checksum,
                    "control_role": group["control_role"],
                    "computed_prospective_split_role": assignment["computed_prospective_split_role"],
                    "dry_run_exclusion_status": assignment["disposition"],
                    "member_prompt_ids": list(prompt_set.prompt_ids),
                    "layer12_cluster_hidden_states": tensor_ref(
                        PACKAGE_PATHS["observer_tensors"],
                        observer_keys["layer12_cluster_hidden_states"],
                        observer_tensors[observer_keys["layer12_cluster_hidden_states"]],
                    ),
                    "attention_mask": tensor_ref(
                        PACKAGE_PATHS["observer_tensors"],
                        observer_keys["attention_mask"],
                        observer_tensors[observer_keys["attention_mask"]],
                    ),
                    "position_ids": tensor_ref(
                        PACKAGE_PATHS["observer_tensors"],
                        observer_keys["position_ids"],
                        observer_tensors[observer_keys["position_ids"]],
                    ),
                    "group_to_tensor_row_mapping": [
                        {"row_index": row_index, "prompt_id": prompt_id}
                        for row_index, prompt_id in enumerate(prompt_set.prompt_ids)
                    ],
                    "fixed_model_config": {
                        "model_id": producer["model_id"],
                        "model_revision": producer["model_revision"],
                        "hidden_size": int(model.config.hidden_size),
                        "num_hidden_layers": int(model.config.num_hidden_layers),
                        "source_layer_index": 12,
                        "token_position": "final_token",
                        "hook_point": "residual_stream",
                    },
                    "prompt_text_persisted": False,
                    "claim_classification": "observer_input_record_only_not_shortcut_evidence",
                }
            )

            replay_keys = {
                "full_sequence_layer12_residual_state": f"{tensor_prefix}__full_sequence_layer12_residual_state",
                "full_sequence_layer24_target_state": f"{tensor_prefix}__full_sequence_layer24_target_state",
                "attention_mask": f"{tensor_prefix}__attention_mask",
                "position_ids": f"{tensor_prefix}__position_ids",
            }
            replay_tensors[replay_keys["full_sequence_layer12_residual_state"]] = layer12.detach().cpu().contiguous()
            replay_tensors[replay_keys["full_sequence_layer24_target_state"]] = layer24_target.detach().cpu().contiguous()
            replay_tensors[replay_keys["attention_mask"]] = attention_mask.detach().cpu().contiguous()
            replay_tensors[replay_keys["position_ids"]] = position_ids.detach().cpu().contiguous()
            replay_rows.append(
                {
                    "schema_version": protocol["baseline_replay_contract"]["record_schema_version"],
                    "group_id": group_id,
                    "baseline_id": protocol["baseline_replay_contract"]["baseline_id"],
                    "artifact_relative_path": PACKAGE_PATHS["replay_tensors"],
                    "tensor_keys": replay_keys,
                    "pinned_blocks": {"start_layer_exclusive": 12, "end_layer_inclusive": 24},
                    "state_max_absolute_error": state_error,
                    "ordered_metric_vector_max_absolute_error": vector_error,
                    "state_tolerance": state_tolerance,
                    "ordered_metric_vector_tolerance": vector_tolerance,
                    "fidelity_passed": state_error <= state_tolerance and vector_error <= vector_tolerance,
                    "shortcut_access_authorized": False,
                    "claim_classification": "direct_replay_instrumentation_only_not_reducibility_evidence",
                }
            )
            cost_entries.extend(
                _cost_entries(
                    group_id=group_id,
                    prompt_count=len(prompt_set.prompt_ids),
                    active_token_count=int(attention_mask.sum().detach().cpu()),
                    hidden_width=int(model.config.hidden_size),
                    pair_count=int(target_metadata["distance_summary"]["pair_count"]),
                    baseline_parameter_count=baseline_parameter_count,
                )
            )

        phase_seconds["full_forward"] = full_forward_seconds
        phase_seconds["direct_replay"] = direct_replay_seconds
        started = time.perf_counter()
        write_jsonl(staging / PACKAGE_PATHS["observer_records"], observer_rows)
        write_jsonl(staging / PACKAGE_PATHS["target_records"], target_rows)
        write_jsonl(staging / PACKAGE_PATHS["replay_records"], replay_rows)
        (staging / PACKAGE_PATHS["observer_tensors"]).parent.mkdir(parents=True, exist_ok=True)
        (staging / PACKAGE_PATHS["replay_tensors"]).parent.mkdir(parents=True, exist_ok=True)
        save_file(observer_tensors, staging / PACKAGE_PATHS["observer_tensors"])
        save_file(replay_tensors, staging / PACKAGE_PATHS["replay_tensors"])
        write_json(
            staging / PACKAGE_PATHS["cost_ledger"],
            {
                "schema_version": protocol["cost_contract"]["ledger_schema_version"],
                "created_at": utc_now(),
                "estimator_version": protocol["cost_contract"]["estimator_version"],
                "primary_unit": "flop_estimate",
                "query_count": len(observer_rows),
                "amortization_queries": len(observer_rows),
                "entries": cost_entries,
                "dry_run_cost_values_claim_bearing": False,
                "g4_selected_shortcut_cost_formula_required": True,
                "claim_classification": "cost_instrumentation_plumbing_only_not_observed_shortcut_gain",
            },
        )
        provenance = provenance_record(
            repo_root=repo_root,
            protocol_path=protocol_path,
            protocol_sha256=protocol_validation["protocol_sha256"],
            assignment_sha256=assignment_sha256,
            unique_run_manifest_id=unique_run_manifest_id,
            prompt_sets=prompt_sets,
            device=device,
        )
        write_json(staging / PACKAGE_PATHS["provenance"], provenance)
        phase_seconds["artifact_write"] = _phase_seconds(started)

        started = time.perf_counter()
        if len(observer_rows) != len(target_rows) or len(target_rows) != len(replay_rows):
            raise RuntimeError("prepublish linkage check failed")
        if any(not row["fidelity_passed"] for row in replay_rows):
            raise RuntimeError("prepublish replay-fidelity check failed")
        phase_seconds["package_validation"] = _phase_seconds(started)
        peak_rss, peak_rss_unit = _peak_rss()
        write_json(
            staging / PACKAGE_PATHS["telemetry"],
            {
                "schema_version": protocol["operations_contract"]["telemetry_schema_version"],
                "started_at": assignment_lock["created_at"],
                "completed_at": utc_now(),
                "phase_seconds": phase_seconds,
                "resources": {
                    "peak_rss": peak_rss,
                    "peak_rss_unit": peak_rss_unit,
                    "device": device,
                    "precision": "float32_persisted_model_native_execution",
                    "group_count": len(observer_rows),
                    "query_count": len(observer_rows),
                },
                "raw_prompts_persisted": False,
                "raw_model_outputs_in_telemetry": False,
                "claim_classification": "operation_telemetry_not_model_or_reducibility_evidence",
            },
        )
        artifacts = _artifact_hashes(staging)
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "package_schema_version": PACKAGE_SCHEMA_VERSION,
            "package_id": unique_run_manifest_id,
            "unique_run_manifest_id": unique_run_manifest_id,
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": protocol_validation["protocol_sha256"],
            "created_at": assignment_lock["created_at"],
            "completed_at": utc_now(),
            "model_load_started_at": model_load_started_at,
            "model_id": producer["model_id"],
            "model_revision": producer["model_revision"],
            "group_ids": protocol_validation["group_ids"],
            "group_count": len(observer_rows),
            "artifacts": artifacts,
            "complete": True,
            "atomic_publish": True,
            "manifest_written_last": True,
            "primary_or_replication_data_present": False,
            "shortcut_training_present": False,
            "scientific_gating_present": False,
            "claim_classification": protocol["claim_classification"],
            "claims_not_supported": list(protocol["claims_not_supported"]),
        }
        write_json(staging / "package_manifest.json", manifest)
        validation = validate_package(
            package_dir=staging,
            protocol=protocol,
            protocol_path=protocol_path,
            consumer_repo_root=consumer_repo_root,
            producer_repo_root=repo_root,
        )
        if not validation["valid"]:
            raise RuntimeError(f"G3R package failed prepublish validation: {validation['required_failures']}")
        os.replace(staging, output_dir)
        print(
            json.dumps(
                {
                    "package_dir": str(output_dir),
                    "package_id": unique_run_manifest_id,
                    "validation": validation,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return output_dir
    except Exception as error:
        failure_path = output_dir.parent / f"{output_dir.name}.{unique_run_manifest_id}.failure.json"
        staged_files = sorted(
            path.relative_to(staging).as_posix()
            for path in staging.rglob("*")
            if path.is_file()
        )
        failure_receipt = {
            "schema_version": "sno.system_resonance_g3r_build_failure.v0.1",
            "protocol_id": protocol.get("protocol_id"),
            "protocol_sha256": protocol_validation.get("protocol_sha256"),
            "unique_run_manifest_id": unique_run_manifest_id,
            "failed_at": utc_now(),
            "error_type": error.__class__.__name__,
            "error_message": str(error),
            "staged_file_paths": staged_files,
            "atomic_package_published": False,
            "staging_cleaned_after_receipt": True,
            "raw_prompts_or_model_outputs_in_receipt": False,
            "claim_classification": "failed_instrument_execution_not_reducibility_evidence",
        }
        try:
            write_json(failure_path, failure_receipt)
        except OSError:
            pass
        raise
    finally:
        if model is not None:
            del model
        if staging.exists():
            shutil.rmtree(staging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the E1 G3R Neural Geometry producer-conformance dry-run package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--consumer-repo-root", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--hf-hub-cache", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    return parser


def validate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate an existing G3R producer-conformance dry-run package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--consumer-repo-root", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--package-dir", required=True, type=Path)
    parser.add_argument("--verify-replay", action="store_true")
    parser.add_argument("--hf-hub-cache", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    build_package(build_parser().parse_args(argv))


def validate_main(argv: list[str] | None = None) -> None:
    args = validate_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    consumer_repo_root = Path(args.consumer_repo_root).resolve()
    protocol_path = Path(args.protocol).resolve()
    protocol = load_json(protocol_path)
    validation = validate_package(
        package_dir=Path(args.package_dir),
        protocol=protocol,
        protocol_path=protocol_path,
        consumer_repo_root=consumer_repo_root,
        producer_repo_root=repo_root,
    )
    output: dict[str, Any] = {"package_validation": validation}
    if args.verify_replay:
        if args.hf_hub_cache is None:
            raise ValueError("--hf-hub-cache is required with --verify-replay")
        replay = verify_replay_from_package(
            package_dir=Path(args.package_dir).resolve(),
            protocol=protocol,
            repo_root=repo_root,
            hf_hub_cache=Path(args.hf_hub_cache).expanduser().resolve(),
            device=args.device,
        )
        output["replay_verification"] = replay
        validation["valid"] = bool(validation["valid"] and replay["valid"])
    if args.output is not None:
        output_path = Path(args.output).resolve()
        assert_path_outside_repo(output_path, repo_root)
        write_json_atomic_new(output_path, output)
    print(json.dumps(output, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
