"""Guard and execute a future one-shot G5 localization measurement.

This is the model-capable producer surface that is intentionally absent from
the synthetic G5 conformance module.  Merely installing the command does not
authorize execution.  It accepts only a future source-bound v0.6 protocol and
preflight receipt, revalidates the frozen model bytes before deserialization,
locks the one-shot attempt before model load, excludes replication, and
publishes a complete outside-Git package atomically.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
from typing import Any
import uuid

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neural_geometry.prompt_sets import load_prompt_set
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, model_cache_snapshot_path
from neural_geometry.system_resonance_g3r import (
    _model_parameter_count,
    _peak_rss,
    canonical_json_sha256,
    load_json,
    load_jsonl,
    sha256_file,
    utc_now,
    write_json,
    write_json_atomic_new,
    write_jsonl,
)
from neural_geometry.system_resonance_g5_localization import (
    EXPECTED_PROTOCOL_SHA256_V06,
    FORMAL_V1_LOCAL_RADIUS,
    FORMAL_V1_METRIC_NAMES,
    PROTOCOL_ID_V06 as DESIGN_PROTOCOL_ID,
    PROTOCOL_SCHEMA_VERSION_V06 as DESIGN_PROTOCOL_SCHEMA_VERSION,
    _prompt_strata,
    _require_cells,
    _require_mapping,
    cell_cost_entries,
    direct_replay_interval,
    evaluate_record_table,
    formal_v1_metric_vector_at_token,
    package_symlinks,
    replay_parameter_count,
    select_observer_token,
    validate_design_protocol,
)
from neural_geometry.system_resonance_model_snapshot_attestation import (
    validate_package as validate_snapshot_attestation_package,
)


EXECUTION_PROTOCOL_SCHEMA_VERSION = "neural-reducibility-localization-execution.v0.6"
EXECUTION_PROTOCOL_ID = "pythia410m-g5-fixed-map-localization-execution.v0.6"
EXECUTION_PROTOCOL_STATUS = "one_shot_localization_execution_authorized"
CONSUMER_EXECUTION_BINDING_STATUS = (
    "consumer_bound_blocked_pending_owner_one_shot_authorization"
)
PREFLIGHT_SCHEMA_VERSION = "system-resonance-neural-g5-execution-preflight.v0.6"
PACKAGE_SCHEMA_VERSION = "sno.system_resonance_g5_scientific_package.v0.1"
MANIFEST_SCHEMA_VERSION = "sno.system_resonance_g5_scientific_manifest.v0.1"
LOCK_SCHEMA_VERSION = "sno.system_resonance_g5_measurement_lock.v0.1"
RECORD_SCHEMA_VERSION = "sno.system_resonance_g5_cell_group_record.v0.1"
RESULT_SCHEMA_VERSION = "sno.system_resonance_g5_cell_results.v0.1"
COST_SCHEMA_VERSION = "sno.system_resonance_g5_cell_cost_ledger.v0.1"
CHECKS_SCHEMA_VERSION = "sno.system_resonance_g5_scientific_checks.v0.1"
TELEMETRY_SCHEMA_VERSION = "sno.system_resonance_g5_scientific_telemetry.v0.1"
VALIDATION_SCHEMA_VERSION = "sno.system_resonance_g5_scientific_validation.v0.1"

MODEL_ID = "EleutherAI/pythia-410m-deduped"
MODEL_REVISION = "c4fc8d586d62df497f1f9b69d66d3ca419992d3e"

EXPECTED_CELL_COUNT = 9
EXPECTED_OPENED_GROUP_COUNT = 26
EXPECTED_OBSERVATION_COUNT = 234
EXPECTED_SEALED_REPLICATION_GROUP_COUNT = 4
EXPECTED_FROZEN_MEASUREMENT = {
    "transfer_mode": "frozen_g4_v04_map_without_refit",
    "refit_or_reselection_permitted": False,
    "normalizer_refit_permitted": False,
    "design_authority": "predecessor_bindings.design_preregistration",
    "measurement_cell_count": EXPECTED_CELL_COUNT,
    "opened_group_count": EXPECTED_OPENED_GROUP_COUNT,
    "observation_count": EXPECTED_OBSERVATION_COUNT,
    "sealed_replication_group_count": EXPECTED_SEALED_REPLICATION_GROUP_COUNT,
    "replication_opened": False,
}
EXPECTED_OPENED_ASSIGNMENTS_SHA256 = (
    "f58063cb478db552b3ae9fa706c2c9d08343b0df49badc743d936b6ec4a39397"
)

PACKAGE_PATHS = {
    "measurement_lock": "execution/measurement_lock.json",
    "records": "records/cell_group_records.jsonl",
    "cell_results": "results/cell_results.json",
    "cost_ledger": "cost/cell_cost_ledger.json",
    "checks": "conformance/checks.json",
    "provenance": "provenance/provenance.json",
    "telemetry": "operations/telemetry.json",
}
REQUIRED_CHECK_IDS = [
    "authorized-source-bound-execution",
    "fresh-model-snapshot-byte-revalidation",
    "pre-model-load-measurement-lock",
    "authorization-consumed-before-model-load",
    "frozen-g4-map-and-normalizers",
    "exact-nine-cell-roster",
    "opened-twentysix-group-roster",
    "replication-remained-sealed",
    "generic-layer-replay",
    "final-and-penultimate-observer-selection",
    "complete-234-record-table",
    "direct-replay-fidelity",
    "all-controls-and-cell-results-retained",
    "cell-specific-cost-accounting",
    "no-raw-neural-payload-persisted",
    "exact-atomic-package",
]

AUTHORIZATION_TRUE = {
    "execution_authorized",
    "model_cache_access_authorized",
    "model_load_authorized",
    "neural_lab_access_authorized",
    "record_generation_authorized",
    "localization_measurement_authorized",
    "cost_profile_evaluation_authorized",
    "explicit_one_shot_authorization_present",
    "authorization_consumed_on_first_model_load_attempt",
}
AUTHORIZATION_FALSE = {
    "shortcut_refit_authorized",
    "boundary_primary_authorized",
    "replication_authorized",
    "upstream_repository_mutation_authorized",
    "atlas_admission_authorized",
    "resonance_episode_evaluation_authorized",
    "product_promotion_authorized",
    "retry_under_same_protocol_authorized",
}
FORBIDDEN_RECORD_KEYS = {
    "activation",
    "activations",
    "hidden_state",
    "hidden_states",
    "logit",
    "logits",
    "model_output",
    "model_outputs",
    "prompt",
    "prompt_text",
    "prompt_texts",
    "tensor",
    "tensors",
}

PromptLoader = Callable[[Path, str], Any]
MetricVector = Callable[..., tuple[list[float], dict[str, Any]]]
ModelLoader = Callable[[Mapping[str, Any], Path], tuple[Any, Any]]
SnapshotValidator = Callable[..., dict[str, Any]]
ReplayInterval = Callable[..., torch.Tensor]


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _require_sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _require_commit(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 40
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a full lowercase Git commit")
    return value


def _inside(root: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{label} path must be non-empty text")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} path must be repository-relative")
    candidate = (root / path).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} path escapes its repository") from error
    return candidate


def _phase_seconds(started: float) -> float:
    return max(time.perf_counter() - started, 1e-9)


def _verify_bound_file(root: Path, binding: Mapping[str, Any], label: str) -> Path:
    if set(binding) != {"role", "path", "sha256"}:
        raise ValueError(f"{label} source binding keys drifted")
    path = _inside(root, binding.get("path"), label)
    expected = _require_sha256(binding.get("sha256"), f"{label} sha256")
    if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
        raise ValueError(f"{label} source binding drifted")
    return path


def _verify_repository_binding(
    root: Path,
    binding: Mapping[str, Any],
    *,
    label: str,
    required_roles: set[str],
) -> str:
    commit = _require_commit(binding.get("merged_commit"), f"{label} commit")
    if binding.get("required_reference") != "origin/main":
        raise ValueError(f"{label} required reference drifted")
    if _git(root, "rev-parse", "HEAD") != commit:
        raise ValueError(f"{label} HEAD is not the frozen merged commit")
    if _git(root, "status", "--porcelain"):
        raise ValueError(f"{label} worktree must be clean")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "origin/main"],
        cwd=root,
        check=False,
    ).returncode != 0:
        raise ValueError(f"{label} commit is not merged to origin/main")
    files = binding.get("source_files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"{label} source file bindings are missing")
    roles: list[str] = []
    for index, item in enumerate(files):
        source = _require_mapping(item, f"{label} source {index}")
        roles.append(str(source.get("role")))
        _verify_bound_file(root, source, f"{label} source {index}")
    if len(roles) != len(set(roles)) or not required_roles.issubset(roles):
        raise ValueError(f"{label} required source roles are missing or duplicated")
    return commit


def _verify_predecessor(
    binding: Mapping[str, Any],
    *,
    expected_id: str,
    expected_path: Path,
    consumer_repo_root: Path,
    label: str,
) -> None:
    if set(binding) != {"protocol_id", "path", "sha256"}:
        raise ValueError(f"{label} predecessor binding keys drifted")
    if binding.get("protocol_id") != expected_id:
        raise ValueError(f"{label} predecessor identity drifted")
    path = _inside(consumer_repo_root, binding.get("path"), label)
    if path != expected_path.resolve() or sha256_file(path) != _require_sha256(
        binding.get("sha256"), f"{label} sha256"
    ):
        raise ValueError(f"{label} predecessor hash drifted")


def _validate_consumer_execution_binding(
    binding: Mapping[str, Any], *, design_protocol_sha256: str
) -> dict[str, Any]:
    """Validate the consumer-owned blocked v0.6 execution/preflight binding.

    The producer consumes Systems Resonance's independent consumer binding
    (``protocols/neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.6.json``)
    instead of the permanently retired v0.3 readiness protocol.  That binding
    must remain blocked with every authorization flag false.
    """
    if (
        binding.get("schema_version") != EXECUTION_PROTOCOL_SCHEMA_VERSION
        or binding.get("protocol_id") != EXECUTION_PROTOCOL_ID
        or binding.get("contract_status") != CONSUMER_EXECUTION_BINDING_STATUS
        or binding.get("evidence_stage") != "E1"
        or binding.get("evidence_stage_ceiling") != "E2"
        or binding.get("execution_authorized") is not False
    ):
        raise ValueError("G5 v0.6 consumer execution binding identity drifted")
    authorization = _require_mapping(
        binding.get("authorization"), "consumer binding authorization"
    )
    if set(authorization) != AUTHORIZATION_TRUE | AUTHORIZATION_FALSE:
        raise ValueError("G5 v0.6 consumer execution binding authorization keys drifted")
    if any(value is not False for value in authorization.values()):
        raise ValueError(
            "G5 v0.6 consumer execution binding must keep every authorization flag false"
        )
    predecessors = _require_mapping(
        binding.get("predecessor_bindings"), "consumer binding predecessors"
    )
    design_binding = _require_mapping(
        predecessors.get("design_preregistration"),
        "consumer binding design preregistration",
    )
    if (
        design_binding.get("protocol_id") != DESIGN_PROTOCOL_ID
        or design_binding.get("file_sha256") != design_protocol_sha256
    ):
        raise ValueError(
            "G5 v0.6 consumer execution binding does not target the v0.6 design preregistration"
        )
    retired = predecessors.get("permanently_retired_predecessors")
    if not isinstance(retired, list) or {
        str(item.get("protocol_id"))
        for item in retired
        if isinstance(item, Mapping)
        and item.get("status") == "permanently_retired_bound_to_invalidated_g4_v0_3"
    } != {
        "pythia410m-g5-fixed-map-localization-preregistration.v0.2",
        "pythia410m-g5-fixed-map-localization-execution-preflight.v0.3",
    }:
        raise ValueError(
            "G5 v0.6 consumer execution binding must retire v0.2/v0.3 predecessors"
        )
    frozen = _require_mapping(
        binding.get("frozen_measurement"), "consumer binding frozen measurement"
    )
    if frozen != EXPECTED_FROZEN_MEASUREMENT:
        raise ValueError(
            "G5 v0.6 consumer execution binding frozen measurement drifted"
        )
    package_contract = _require_mapping(
        binding.get("package_contract"), "consumer binding package contract"
    )
    if (
        package_contract.get("required_check_ids_v06") != REQUIRED_CHECK_IDS
        or package_contract.get("record_count_required") != EXPECTED_OBSERVATION_COUNT
        or package_contract.get("required_artifact_paths")
        != list(PACKAGE_PATHS.values())
    ):
        raise ValueError("G5 v0.6 consumer execution binding package contract drifted")
    return {
        "protocol_id": EXECUTION_PROTOCOL_ID,
        "design_protocol_sha256": design_protocol_sha256,
        "frozen_measurement": frozen,
    }


def validate_execution_protocol(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    design_protocol_path: Path,
    readiness_protocol_path: Path,
    repo_root: Path,
    consumer_repo_root: Path,
    design_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the future v0.6 authority without reading model-cache bytes."""

    if (
        protocol.get("schema_version") != EXECUTION_PROTOCOL_SCHEMA_VERSION
        or protocol.get("protocol_id") != EXECUTION_PROTOCOL_ID
        or protocol.get("evidence_stage") != "E1"
        or protocol.get("evidence_stage_ceiling") != "E2"
    ):
        raise ValueError("unsupported or unauthorized G5 execution protocol identity")

    authorization = _require_mapping(protocol.get("authorization"), "authorization")
    if set(authorization) != AUTHORIZATION_TRUE | AUTHORIZATION_FALSE:
        raise ValueError("G5 execution authorization keys drifted")
    if any(authorization.get(flag) is not True for flag in AUTHORIZATION_TRUE):
        raise ValueError("G5 one-shot execution authorization is incomplete")
    if any(authorization.get(flag) is not False for flag in AUTHORIZATION_FALSE):
        raise ValueError("G5 refit, replication, retry, or promotion was authorized")
    if protocol.get("contract_status") != EXECUTION_PROTOCOL_STATUS:
        raise ValueError("unsupported or unauthorized G5 execution protocol identity")
    protocol_sha256 = sha256_file(protocol_path)

    design_protocol = load_json(design_protocol_path)
    if (
        design_protocol.get("schema_version") != DESIGN_PROTOCOL_SCHEMA_VERSION
        or design_protocol.get("protocol_id") != DESIGN_PROTOCOL_ID
        or sha256_file(design_protocol_path) != EXPECTED_PROTOCOL_SHA256_V06
    ):
        raise ValueError(
            "G5 execution requires the v0.6 design preregistration; v0.2 and v0.3 are permanently retired"
        )
    bundle_protocol = _require_mapping(design_bundle.get("protocol"), "design protocol")
    if (
        bundle_protocol.get("schema_version") != DESIGN_PROTOCOL_SCHEMA_VERSION
        or bundle_protocol.get("protocol_id") != DESIGN_PROTOCOL_ID
    ):
        raise ValueError("G5 execution design bundle is not the v0.6 design")

    predecessors = _require_mapping(
        protocol.get("predecessor_bindings"), "predecessor bindings"
    )
    _verify_predecessor(
        _require_mapping(predecessors.get("design_protocol"), "design predecessor"),
        expected_id=DESIGN_PROTOCOL_ID,
        expected_path=design_protocol_path,
        consumer_repo_root=consumer_repo_root,
        label="design protocol",
    )
    _verify_predecessor(
        _require_mapping(
            predecessors.get("execution_readiness_preflight"),
            "readiness predecessor",
        ),
        expected_id=EXECUTION_PROTOCOL_ID,
        expected_path=readiness_protocol_path,
        consumer_repo_root=consumer_repo_root,
        label="consumer-v0.6-execution-binding",
    )

    sources = _require_mapping(protocol.get("source_bindings"), "source bindings")
    producer_commit = _verify_repository_binding(
        repo_root,
        _require_mapping(sources.get("producer"), "producer source binding"),
        label="producer",
        required_roles={
            "g5_scientific_execution_entrypoint",
            "g5_localization_kernels",
            "producer_entrypoint_manifest",
            "producer_dependency_lock",
        },
    )
    consumer_commit = _verify_repository_binding(
        consumer_repo_root,
        _require_mapping(sources.get("consumer"), "consumer source binding"),
        label="consumer",
        required_roles={
            "g5_execution_preflight_validator",
            "g5_scientific_package_validator",
            "consumer_entrypoint_manifest",
            "consumer_dependency_lock",
        },
    )

    model = _require_mapping(protocol.get("model_binding"), "model binding")
    if (
        model.get("model_id") != MODEL_ID
        or model.get("revision") != MODEL_REVISION
        or not isinstance(model.get("attestation_package_id"), str)
        or not model.get("attestation_package_id")
        or model.get("fresh_cache_revalidation_required_before_model_load") is not True
        or model.get("exact_file_count") != 8
        or model.get("total_size_bytes") != 1_824_952_788
    ):
        raise ValueError("G5 frozen model identity or revalidation rule drifted")
    _require_sha256(model.get("attestation_manifest_sha256"), "attestation manifest")

    consumer_binding = _validate_consumer_execution_binding(
        load_json(readiness_protocol_path),
        design_protocol_sha256=EXPECTED_PROTOCOL_SHA256_V06,
    )
    frozen = _require_mapping(protocol.get("frozen_measurement"), "frozen measurement")
    if frozen != EXPECTED_FROZEN_MEASUREMENT:
        raise ValueError("G5 v0.6 frozen measurement drifted from the v0.6 design")
    if frozen != consumer_binding["frozen_measurement"]:
        raise ValueError(
            "G5 v0.6 measurement changed the consumer-bound frozen design"
        )
    bundle_protocol = _require_mapping(design_bundle.get("protocol"), "design protocol")
    if (
        bundle_protocol["measurement_design"]["prompt_roster"][
            "opened_assignments_sha256"
        ]
        != EXPECTED_OPENED_ASSIGNMENTS_SHA256
    ):
        raise ValueError("G5 opened assignment binding drifted")

    prospective = _require_mapping(
        protocol.get("prospective_execution"), "prospective execution"
    )
    run_id = prospective.get("one_shot_run_id")
    if (
        not isinstance(run_id, str)
        or not run_id.startswith("pythia410m-g5-localization-")
        or prospective.get("authorized_attempt_count") != 1
        or prospective.get("maximum_attempt_count") != 1
        or prospective.get("no_overwrite_required") is not True
        or prospective.get("retry_under_same_protocol_permitted") is not False
    ):
        raise ValueError("G5 one-shot run identity or attempt policy drifted")

    package = _require_mapping(protocol.get("package_contract"), "package contract")
    if (
        package.get("required_artifact_paths") != list(PACKAGE_PATHS.values())
        or package.get("exact_file_set_required") is not True
        or package.get("symlinks_forbidden") is not True
        or package.get("atomic_publish_required") is not True
        or package.get("manifest_written_last") is not True
        or package.get("artifact_hash_and_size_required") is not True
        or package.get("attempt_and_failure_receipts_outside_package_required") is not True
        or package.get("prompt_logits_and_raw_hidden_states_persisted") is not False
        or package.get("complete_cell_group_table_required") is not True
    ):
        raise ValueError("G5 scientific package contract drifted")

    claims = protocol.get("claims_not_supported")
    if not isinstance(claims, list) or not all(
        isinstance(claim, str) and claim for claim in claims
    ):
        raise ValueError("G5 unsupported-claim inventory is missing")
    claim_text = " ".join(claims).lower()
    if any(
        marker not in claim_text
        for marker in ("fresh", "replication", "scaling", "allometry", "resonance", "product")
    ):
        raise ValueError("G5 unsupported-claim inventory is incomplete")

    return {
        "valid": True,
        "protocol_sha256": protocol_sha256,
        "one_shot_run_id": run_id,
        "producer_commit": producer_commit,
        "consumer_commit": consumer_commit,
        "model_binding": model,
    }


def validate_preflight_receipt(
    receipt: Mapping[str, Any],
    *,
    receipt_path: Path,
    binding: Mapping[str, Any],
) -> dict[str, Any]:
    if (
        receipt.get("schema_version") != PREFLIGHT_SCHEMA_VERSION
        or receipt.get("valid") is not True
        or receipt.get("execution_ready") is not True
        or receipt.get("scientific_execution_authorized") is not True
        or receipt.get("replication_authorized") is not False
        or receipt.get("shortcut_refit_authorized") is not False
        or receipt.get("protocol_sha256") != binding["protocol_sha256"]
        or receipt.get("one_shot_run_id") != binding["one_shot_run_id"]
        or receipt.get("producer_commit") != binding["producer_commit"]
        or receipt.get("consumer_commit") != binding["consumer_commit"]
        or receipt.get("producer_must_revalidate_model_bytes") is not True
        or receipt.get("authorization_consumed_on_model_load_attempt") is not True
    ):
        raise ValueError("Systems Resonance G5 execution preflight is invalid")
    normalized = dict(receipt)
    claimed_hash = normalized.pop("receipt_sha256", None)
    if canonical_json_sha256(normalized) != claimed_hash:
        raise ValueError("Systems Resonance G5 preflight receipt hash drifted")
    for field in ("package_dir", "attempt_receipt", "failure_receipt"):
        value = receipt.get(field)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"Systems Resonance G5 preflight {field} is invalid")
    return {
        "valid": True,
        "receipt_sha256": sha256_file(receipt_path),
        "package_dir": receipt.get("package_dir"),
        "attempt_receipt": receipt.get("attempt_receipt"),
        "failure_receipt": receipt.get("failure_receipt"),
    }


def validate_execution_binding(
    *,
    protocol_path: Path,
    design_protocol_path: Path,
    readiness_protocol_path: Path,
    preflight_path: Path,
    repo_root: Path,
    consumer_repo_root: Path,
) -> dict[str, Any]:
    """Fail closed before cache access, deserialization, or record generation."""

    design_protocol = load_json(design_protocol_path)
    design_bundle = validate_design_protocol(
        design_protocol,
        protocol_path=design_protocol_path,
        consumer_repo_root=consumer_repo_root,
        required_schema_version=DESIGN_PROTOCOL_SCHEMA_VERSION,
    )
    protocol = load_json(protocol_path)
    binding = validate_execution_protocol(
        protocol,
        protocol_path=protocol_path,
        design_protocol_path=design_protocol_path,
        readiness_protocol_path=readiness_protocol_path,
        repo_root=repo_root,
        consumer_repo_root=consumer_repo_root,
        design_bundle=design_bundle,
    )
    preflight = validate_preflight_receipt(
        load_json(preflight_path),
        receipt_path=preflight_path,
        binding=binding,
    )
    return {
        **binding,
        **preflight,
        "protocol": protocol,
        "design_bundle": design_bundle,
    }


def _walk_keys(value: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            keys.append(str(key).lower())
            keys.extend(_walk_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.extend(_walk_keys(child))
    return keys


def _contains_forbidden_record_payload(value: Any) -> bool:
    for key in _walk_keys(value):
        if key in {"prompt_persisted", "raw_neural_state_persisted"}:
            continue
        if key in FORBIDDEN_RECORD_KEYS or any(
            marker in key
            for marker in ("activation", "hidden_state", "logit", "model_output", "prompt_text")
        ):
            return True
    return False


def _validate_record_metric_metadata(
    record: Mapping[str, Any], design_protocol: Mapping[str, Any]
) -> None:
    shortcut = _require_mapping(
        design_protocol.get("frozen_shortcut"), "frozen shortcut"
    )
    if shortcut.get("metric_names") != list(FORMAL_V1_METRIC_NAMES):
        raise ValueError("G5 frozen metric names drifted from formal-v1")
    expected_names = list(FORMAL_V1_METRIC_NAMES)
    for metadata_key, vector_key in (
        ("input_metric_metadata", "input_vector"),
        ("target_metric_metadata", "target_vector"),
    ):
        metadata = _require_mapping(
            record.get(metadata_key), f"G5 scientific {metadata_key}"
        )
        if metadata.get("metric_names") != expected_names:
            raise ValueError("G5 scientific record metric basis drifted from formal-v1")
        if metadata.get("metric_namespace") == "canonical_sno_metrics_v0":
            raise ValueError("G5 scientific record uses the legacy v0 metric adapter")
        metrics = _require_mapping(
            metadata.get("metrics"), f"G5 scientific {metadata_key} metrics"
        )
        if set(metrics) != set(expected_names):
            raise ValueError("G5 scientific record metric key set drifted")
        if metadata.get("local_radius") != FORMAL_V1_LOCAL_RADIUS:
            raise ValueError("G5 scientific record local_radius drifted")
        scale_fit = metadata.get("scale_fit")
        if (
            not isinstance(scale_fit, (int, float))
            or isinstance(scale_fit, bool)
            or not math.isfinite(float(scale_fit))
            or float(scale_fit) <= 0.0
        ):
            raise ValueError("G5 scientific record scale_fit is invalid")
        if (
            metadata.get("pair_count") != record.get("pair_count")
            or metadata.get("unit_count") != record.get("distance_unit_count")
        ):
            raise ValueError("G5 scientific record metric pair counts drifted")
        vector = record.get(vector_key)
        if not isinstance(vector, list) or len(vector) != len(expected_names):
            raise ValueError("G5 scientific record metric vector is invalid")
        for index, name in enumerate(expected_names):
            value = float(metrics[name])
            if (
                not math.isfinite(value)
                or abs(float(vector[index]) - value) > 1e-12
            ):
                raise ValueError(
                    "G5 scientific record metric metadata disagrees with vector"
                )


def validate_scientific_records(
    records: Sequence[Mapping[str, Any]], bundle: Mapping[str, Any]
) -> dict[str, Any]:
    if len(records) != EXPECTED_OBSERVATION_COUNT:
        raise ValueError(
            f"G5 scientific package must contain exactly {EXPECTED_OBSERVATION_COUNT} records"
        )
    if _contains_forbidden_record_payload(records):
        raise ValueError("G5 scientific records contain a forbidden raw payload field")
    protocol = _require_mapping(bundle.get("protocol"), "design protocol")
    design = _require_mapping(protocol.get("measurement_design"), "measurement design")
    cells = [
        *_require_cells(design.get("final_token_neighbor_cells"), "final cells"),
        _require_mapping(design.get("observer_ablation_cell"), "observer cell"),
    ]
    expected_cells = {str(cell["cell_id"]): cell for cell in cells}
    opened = bundle.get("opened_assignments")
    if not isinstance(opened, list) or len(opened) != EXPECTED_OPENED_GROUP_COUNT:
        raise ValueError(
            f"G5 scientific record validation requires {EXPECTED_OPENED_GROUP_COUNT} opened groups"
        )
    expected_groups = {str(row["group_id"]): row for row in opened}
    expected_role_counts = _require_mapping(
        bundle.get("expected_role_counts"), "expected role counts"
    )
    assignment_lock = _require_mapping(bundle.get("assignment_lock"), "assignment lock")
    roster_rows = assignment_lock.get("roster")
    if not isinstance(roster_rows, list):
        raise ValueError("G5 scientific validation requires the frozen G4 roster")
    roster = {
        str(row["prompt_set_id"]): row
        for row in roster_rows
        if isinstance(row, Mapping) and isinstance(row.get("prompt_set_id"), str)
    }
    seen_ids: set[str] = set()
    coverage: Counter[str] = Counter()
    roles_by_cell: dict[str, Counter[str]] = {
        cell_id: Counter() for cell_id in expected_cells
    }
    replay_tolerance = float(
        protocol["evaluation_policy"].get("direct_replay_fidelity_tolerance", 0.0001)
    )
    for value in records:
        row = _require_mapping(value, "scientific record")
        if row.get("schema_version") != RECORD_SCHEMA_VERSION:
            raise ValueError("G5 scientific record schema drifted")
        _validate_record_metric_metadata(row, protocol)
        record_id = row.get("record_id")
        if not isinstance(record_id, str) or not record_id or record_id in seen_ids:
            raise ValueError("G5 scientific record IDs must be unique non-empty text")
        seen_ids.add(record_id)
        cell_id = str(row.get("cell_id"))
        group_id = str(row.get("group_id"))
        cell = expected_cells.get(cell_id)
        assignment = expected_groups.get(group_id)
        if cell is None or assignment is None:
            raise ValueError("G5 scientific record contains an unbound cell or group")
        if (
            row.get("role") == "replication"
            or row.get("role") != assignment.get("role")
            or row.get("prompt_set_id") != assignment.get("prompt_set_id")
            or row.get("assignment_sha256") != assignment.get("assignment_sha256")
        ):
            raise ValueError("G5 scientific record opened-group role drifted")
        roster_row = _require_mapping(roster.get(str(row.get("prompt_set_id"))), "roster row")
        if (
            row.get("prompt_set_sha256") != roster_row.get("sha256")
            or row.get("prompt_count") != roster_row.get("prompt_count")
        ):
            raise ValueError("G5 scientific prompt-set provenance drifted")
        if any(
            row.get(field) != cell.get(field)
            for field in (
                "axis_id",
                "source_layer_index",
                "target_layer_index",
                "source_token_position",
                "target_token_position",
                "horizon",
            )
        ):
            raise ValueError("G5 scientific record cell binding drifted")
        expected_scope = bool(cell.get("atlas_scope_expansion_eligible", True))
        if row.get("atlas_scope_expansion_eligible") is not expected_scope:
            raise ValueError("G5 scientific record atlas-scope flag drifted")
        for field in (
            "input_vector",
            "target_vector",
            "direct_replay_vector",
            "flat_feature_vector",
        ):
            vector = np.asarray(row.get(field), dtype=np.float64)
            if vector.shape != (4,) or not np.isfinite(vector).all():
                raise ValueError(f"G5 scientific {field} must be a finite four-vector")
        replay_error = float(row.get("direct_replay_vector_max_absolute_error", math.inf))
        state_error = float(row.get("direct_replay_state_max_absolute_error", math.inf))
        if (
            not math.isfinite(replay_error)
            or not math.isfinite(state_error)
            or replay_error > replay_tolerance
            or state_error > replay_tolerance
            or row.get("direct_replay_fidelity_passed") is not True
        ):
            raise ValueError("G5 direct replay fidelity failed")
        for field in (
            "baseline_execution_flops",
            "baseline_verification_flops",
            "shortcut_frame_flops",
            "shortcut_affine_inference_flops",
            "prompt_count",
            "active_token_count",
            "distance_unit_count",
            "pair_count",
            "replay_parameter_count",
        ):
            number = row.get(field)
            if not isinstance(number, int) or number < 0:
                raise ValueError(f"G5 scientific cost field is invalid: {field}")
        prompt_count = row["prompt_count"]
        distance_unit_count = row["distance_unit_count"]
        if (
            row.get("active_token_count", 0) < prompt_count
            or distance_unit_count < 1
            or distance_unit_count > prompt_count
            or row.get("pair_count")
            != distance_unit_count * (distance_unit_count - 1) // 2
        ):
            raise ValueError("G5 scientific prompt or pair counts drifted")
        if (
            row.get("model_loaded") is not True
            or row.get("synthetic_fixture") is not False
            or row.get("prompt_persisted") is not False
            or row.get("raw_neural_state_persisted") is not False
        ):
            raise ValueError("G5 scientific record persistence boundary drifted")
        coverage[cell_id] += 1
        roles_by_cell[cell_id][str(row["role"])] += 1
    if coverage != Counter(
        {cell_id: EXPECTED_OPENED_GROUP_COUNT for cell_id in expected_cells}
    ):
        raise ValueError("G5 scientific cell coverage drifted")
    if any(
        dict(counts) != dict(expected_role_counts) for counts in roles_by_cell.values()
    ):
        raise ValueError("G5 scientific per-cell role coverage drifted")
    return {
        "valid": True,
        "record_count": EXPECTED_OBSERVATION_COUNT,
        "cell_count": EXPECTED_CELL_COUNT,
        "opened_group_count": EXPECTED_OPENED_GROUP_COUNT,
        "replication_opened": False,
    }


def _metric_protocol(design_protocol: Mapping[str, Any]) -> dict[str, Any]:
    shortcut = _require_mapping(
        design_protocol.get("frozen_shortcut"), "frozen shortcut"
    )
    if shortcut.get("metric_names") != list(FORMAL_V1_METRIC_NAMES):
        raise ValueError("G5 design frozen metric names drifted from formal-v1")
    return {
        "metric_names": list(FORMAL_V1_METRIC_NAMES),
        "local_radius": FORMAL_V1_LOCAL_RADIUS,
        "design_protocol_id": str(design_protocol.get("protocol_id")),
    }


def forward_hidden_states(
    forward_model: Any, encoded: Mapping[str, torch.Tensor]
) -> Any:
    """Run the model without a 2D ``position_ids`` override.

    Boosting GPT-NeoX with an explicit two-dimensional ``position_ids`` tensor
    introduces a RoPE broadcast drift relative to the G4 v0.4 anchor forward
    pass.  Omitting the override keeps layer-12/layer-24 anchor parity at
    ``0.00e+00``.  Callers must hold ``torch.inference_mode()`` and pass
    ``use_cache=False``.
    """
    return forward_model(**dict(encoded), output_hidden_states=True, use_cache=False)


def generate_scientific_records(
    *,
    model: Any,
    tokenizer: Any,
    repo_root: Path,
    bundle: Mapping[str, Any],
    prompt_loader: PromptLoader = load_prompt_set,
    metric_vector: MetricVector = formal_v1_metric_vector_at_token,
    replay_interval: ReplayInterval = direct_replay_interval,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Generate the exact opened-group table; caller owns model authorization."""

    protocol = _require_mapping(bundle.get("protocol"), "design protocol")
    design = _require_mapping(protocol.get("measurement_design"), "measurement design")
    cells = [
        *_require_cells(design.get("final_token_neighbor_cells"), "final cells"),
        _require_mapping(design.get("observer_ablation_cell"), "observer cell"),
    ]
    opened = bundle.get("opened_assignments")
    assignment_lock = _require_mapping(bundle.get("assignment_lock"), "assignment lock")
    roster_rows = assignment_lock.get("roster")
    if (
        not isinstance(opened, list)
        or len(opened) != EXPECTED_OPENED_GROUP_COUNT
        or not isinstance(roster_rows, list)
    ):
        raise ValueError("G5 generation requires the exact opened roster")
    roster = {
        str(row["prompt_set_id"]): row
        for row in roster_rows
        if isinstance(row, Mapping) and isinstance(row.get("prompt_set_id"), str)
    }
    metric_protocol = _metric_protocol(protocol)
    model_parameter_count = _model_parameter_count(model)
    records: list[dict[str, Any]] = []
    generation_seconds = 0.0
    replay_seconds = 0.0
    for assignment in opened:
        if assignment.get("role") == "replication":
            raise RuntimeError("replication assignment entered the opened G5 roster")
        prompt_set_id = str(assignment["prompt_set_id"])
        prompt_set = prompt_loader(repo_root, prompt_set_id)
        encoded = tokenizer(prompt_set.prompt_texts, return_tensors="pt", padding=True)
        if not isinstance(encoded, Mapping):
            raise TypeError("tokenizer must return a tensor mapping")
        input_ids = encoded.get("input_ids")
        attention_mask = encoded.get("attention_mask")
        if (
            not isinstance(input_ids, torch.Tensor)
            or not isinstance(attention_mask, torch.Tensor)
            or input_ids.ndim != 2
            or attention_mask.shape != input_ids.shape
        ):
            raise ValueError("tokenizer output is missing aligned input IDs and mask")
        position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        position_ids = position_ids.expand(input_ids.shape[0], -1)
        forward_model = (
            model.gpt_neox
            if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "embed_in")
            else model
        )
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = forward_hidden_states(forward_model, encoded)
        generation_seconds += _phase_seconds(started)
        hidden_states = getattr(outputs, "hidden_states", None)
        if not isinstance(hidden_states, (tuple, list)) or len(hidden_states) != 25:
            raise RuntimeError("Pythia 410M must expose exactly 25 hidden-state frames")
        roster_row = _require_mapping(roster.get(prompt_set_id), "G4 roster row")
        prompt_count = len(prompt_set.prompt_ids)
        active_token_count = int(attention_mask.sum())
        for cell in cells:
            source_index = int(cell["source_layer_index"])
            target_index = int(cell["target_layer_index"])
            source_state = hidden_states[source_index].detach()
            target_state = hidden_states[target_index].detach()
            input_vector, input_metadata = metric_vector(
                full_sequence_state=source_state,
                attention_mask=attention_mask,
                prompt_set=prompt_set,
                metric_protocol=metric_protocol,
                token_position=str(cell["source_token_position"]),
            )
            target_vector, target_metadata = metric_vector(
                full_sequence_state=target_state,
                attention_mask=attention_mask,
                prompt_set=prompt_set,
                metric_protocol=metric_protocol,
                token_position=str(cell["target_token_position"]),
            )
            started = time.perf_counter()
            with torch.inference_mode():
                replay = replay_interval(
                    model=model,
                    source_state=source_state,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    source_layer_index=source_index,
                    target_layer_index=target_index,
                )
            replay_seconds += _phase_seconds(started)
            replay_vector, _ = metric_vector(
                full_sequence_state=replay,
                attention_mask=attention_mask,
                prompt_set=prompt_set,
                metric_protocol=metric_protocol,
                token_position=str(cell["target_token_position"]),
            )
            state_error = float(torch.max(torch.abs(replay - target_state)))
            vector_error = max(
                abs(float(left) - float(right))
                for left, right in zip(target_vector, replay_vector, strict=True)
            )
            source_observer = select_observer_token(
                source_state,
                attention_mask,
                str(cell["source_token_position"]),
            ).float()
            flat_features = [
                float(prompt_count),
                float(torch.linalg.vector_norm(source_observer, dim=1).mean()),
                float(model_parameter_count),
                float(cell["horizon"]),
            ]
            replay_parameters = replay_parameter_count(
                model,
                source_layer_index=source_index,
                target_layer_index=target_index,
            )
            distance = _require_mapping(target_metadata.get("distance_summary"), "distance summary")
            pair_count = int(distance["pair_count"])
            distance_unit_count = int(distance.get("distance_unit_count", prompt_count))
            costs = cell_cost_entries(
                group_id=str(assignment["group_id"]),
                cell_id=str(cell["cell_id"]),
                prompt_count=prompt_count,
                active_token_count=active_token_count,
                hidden_width=int(model.config.hidden_size),
                pair_count=pair_count,
                replay_parameter_count_value=replay_parameters,
                horizon=int(cell["horizon"]),
            )
            records.append(
                {
                    "schema_version": RECORD_SCHEMA_VERSION,
                    "record_id": f"g5_scientific__{cell['cell_id']}__{prompt_set_id}",
                    "cell_id": cell["cell_id"],
                    "axis_id": cell["axis_id"],
                    "source_layer_index": source_index,
                    "target_layer_index": target_index,
                    "source_token_position": cell["source_token_position"],
                    "target_token_position": cell["target_token_position"],
                    "horizon": int(cell["horizon"]),
                    "atlas_scope_expansion_eligible": bool(
                        cell.get("atlas_scope_expansion_eligible", True)
                    ),
                    "group_id": assignment["group_id"],
                    "prompt_set_id": prompt_set_id,
                    "prompt_set_sha256": prompt_set.checksum,
                    "role": assignment["role"],
                    "assignment_sha256": assignment["assignment_sha256"],
                    "prompt_strata": _prompt_strata(roster_row),
                    "input_vector": [float(value) for value in input_vector],
                    "target_vector": [float(value) for value in target_vector],
                    "direct_replay_vector": [float(value) for value in replay_vector],
                    "flat_feature_vector": flat_features,
                    "input_metric_metadata": input_metadata,
                    "target_metric_metadata": target_metadata,
                    "direct_replay_state_max_absolute_error": state_error,
                    "direct_replay_vector_max_absolute_error": vector_error,
                    "direct_replay_fidelity_passed": state_error <= 0.0001
                    and vector_error <= 0.0001,
                    **costs,
                    "prompt_count": prompt_count,
                    "active_token_count": active_token_count,
                    "distance_unit_count": distance_unit_count,
                    "pair_count": pair_count,
                    "replay_parameter_count": replay_parameters,
                    "synthetic_fixture": False,
                    "model_loaded": True,
                    "prompt_persisted": False,
                    "raw_neural_state_persisted": False,
                }
            )
        del outputs, hidden_states
    validate_scientific_records(records, bundle)
    return records, {
        "model_forward_seconds": generation_seconds,
        "direct_replay_seconds": replay_seconds,
    }


def load_model_runtime(
    model_binding: Mapping[str, Any], hf_hub_cache: Path
) -> tuple[Any, Any]:
    snapshot = model_cache_snapshot_path(
        hf_hub_cache,
        str(model_binding["model_id"]),
        str(model_binding["revision"]),
    )
    if not snapshot.is_dir():
        raise RuntimeError(f"frozen local model snapshot is missing: {snapshot}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_binding["model_id"],
        revision=model_binding["revision"],
        cache_dir=str(hf_hub_cache),
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_binding["model_id"],
        revision=model_binding["revision"],
        cache_dir=str(hf_hub_cache),
        local_files_only=True,
    )
    model.to("cpu")
    model.eval()
    return tokenizer, model


def _artifact_hashes(package_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        role: {
            "path": relative,
            "sha256": sha256_file(package_dir / relative),
            "size_bytes": (package_dir / relative).stat().st_size,
        }
        for role, relative in PACKAGE_PATHS.items()
    }


def _candidate_count(result: Mapping[str, Any]) -> int:
    rows = result.get("cell_results")
    if not isinstance(rows, list):
        return 0
    return sum(
        row.get("classification") == "candidate_fixed_map_neighbor"
        and row.get("atlas_scope_expansion_eligible") is True
        for row in rows
        if isinstance(row, Mapping)
    )


def _build_checks(
    records: Sequence[Mapping[str, Any]],
    result: Mapping[str, Any],
    cost: Mapping[str, Any],
    measurement_lock: Mapping[str, Any],
) -> dict[str, Any]:
    statuses = {
        "authorized-source-bound-execution": measurement_lock.get("source_binding_valid") is True,
        "fresh-model-snapshot-byte-revalidation": measurement_lock.get(
            "fresh_model_snapshot_byte_revalidation_passed"
        )
        is True,
        "pre-model-load-measurement-lock": measurement_lock.get("locked_before_model_load")
        is True,
        "authorization-consumed-before-model-load": measurement_lock.get(
            "authorization_consumed_on_model_load_attempt"
        )
        is True,
        "frozen-g4-map-and-normalizers": measurement_lock.get("g4_map_refit") is False,
        "exact-nine-cell-roster": result.get("every_cell_reported") is True,
        "opened-twentysix-group-roster": len({row["group_id"] for row in records})
        == EXPECTED_OPENED_GROUP_COUNT,
        "replication-remained-sealed": all(row.get("role") != "replication" for row in records),
        "generic-layer-replay": all(row.get("direct_replay_fidelity_passed") is True for row in records),
        "final-and-penultimate-observer-selection": {
            row.get("source_token_position") for row in records
        }
        == {"final_token", "penultimate_token"},
        "complete-234-record-table": len(records) == EXPECTED_OBSERVATION_COUNT,
        "direct-replay-fidelity": max(
            float(row["direct_replay_vector_max_absolute_error"]) for row in records
        )
        <= 0.0001,
        "all-controls-and-cell-results-retained": all(
            len(row.get("controls", {})) == 4 for row in result.get("cell_results", [])
        ),
        "cell-specific-cost-accounting": cost.get("cell_count") == 9,
        "no-raw-neural-payload-persisted": not _contains_forbidden_record_payload(records),
        "exact-atomic-package": True,
    }
    if set(statuses) != set(REQUIRED_CHECK_IDS) or not all(statuses.values()):
        raise ValueError("G5 scientific conformance checks failed")
    return {
        "schema_version": CHECKS_SCHEMA_VERSION,
        "required_check_ids": REQUIRED_CHECK_IDS,
        "checks": [
            {"check_id": check_id, "status": "pass"}
            for check_id in REQUIRED_CHECK_IDS
        ],
        "all_required_checks_passed": True,
        "scientific_gate_evaluated": True,
        "replication_opened": False,
    }


def validate_local_package(
    *,
    package_dir: Path,
    execution_protocol_path: Path,
    design_protocol_path: Path,
    consumer_repo_root: Path,
) -> dict[str, Any]:
    if package_symlinks(package_dir):
        raise ValueError("G5 scientific package contains symlinks")
    expected_files = set(PACKAGE_PATHS.values()) | {"package_manifest.json"}
    observed_files = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    if observed_files != expected_files:
        raise ValueError("G5 scientific package file set is not exact")
    execution_protocol = load_json(execution_protocol_path)
    execution_sha256 = sha256_file(execution_protocol_path)
    design_bundle = validate_design_protocol(
        load_json(design_protocol_path),
        protocol_path=design_protocol_path,
        consumer_repo_root=consumer_repo_root,
    )
    manifest = load_json(package_dir / "package_manifest.json")
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("package_schema_version") != PACKAGE_SCHEMA_VERSION
        or not isinstance(manifest.get("package_id"), str)
        or not manifest.get("package_id")
        or manifest.get("protocol_id") != EXECUTION_PROTOCOL_ID
        or manifest.get("protocol_sha256") != execution_sha256
        or manifest.get("one_shot_run_id")
        != execution_protocol.get("prospective_execution", {}).get("one_shot_run_id")
        or manifest.get("record_count") != EXPECTED_OBSERVATION_COUNT
        or manifest.get("cell_count") != EXPECTED_CELL_COUNT
        or manifest.get("complete") is not True
        or manifest.get("atomic_publish") is not True
        or manifest.get("manifest_written_last") is not True
        or manifest.get("authorization_consumed") is not True
        or manifest.get("replication_opened") is not False
        or manifest.get("retry_under_same_protocol_authorized") is not False
        or manifest.get("evidence_stage") != "E2"
        or manifest.get("claims_not_supported")
        != execution_protocol.get("claims_not_supported")
    ):
        raise ValueError("G5 scientific manifest boundary drifted")
    if manifest.get("artifacts") != _artifact_hashes(package_dir):
        raise ValueError("G5 scientific artifact binding failed")
    records = load_jsonl(package_dir / PACKAGE_PATHS["records"])
    validate_scientific_records(records, design_bundle)
    expected_result, expected_cost = evaluate_record_table(
        records,
        design_bundle,
        result_schema_version=RESULT_SCHEMA_VERSION,
        cost_schema_version=COST_SCHEMA_VERSION,
        protocol_id=EXECUTION_PROTOCOL_ID,
        protocol_sha256=execution_sha256,
        model_loaded=True,
        scientific_gate_evaluated=True,
        claim_classification=(
            "exact_opened_roster_g5_localization_result_no_fresh_prompt_scaling_"
            "allometry_mechanism_resonance_or_product_claim"
        ),
    )
    if canonical_json_sha256(expected_result) != canonical_json_sha256(
        load_json(package_dir / PACKAGE_PATHS["cell_results"])
    ):
        raise ValueError("G5 scientific cell-result replay disagrees")
    if canonical_json_sha256(expected_cost) != canonical_json_sha256(
        load_json(package_dir / PACKAGE_PATHS["cost_ledger"])
    ):
        raise ValueError("G5 scientific cost replay disagrees")
    lock = load_json(package_dir / PACKAGE_PATHS["measurement_lock"])
    expected_checks = _build_checks(records, expected_result, expected_cost, lock)
    if canonical_json_sha256(expected_checks) != canonical_json_sha256(
        load_json(package_dir / PACKAGE_PATHS["checks"])
    ):
        raise ValueError("G5 scientific check replay disagrees")
    provenance = load_json(package_dir / PACKAGE_PATHS["provenance"])
    telemetry = load_json(package_dir / PACKAGE_PATHS["telemetry"])
    if (
        lock.get("schema_version") != LOCK_SCHEMA_VERSION
        or lock.get("protocol_sha256") != execution_sha256
        or lock.get("locked_before_model_load") is not True
        or lock.get("replication_authorized") is not False
        or lock.get("g4_map_refit") is not False
        or provenance.get("scientific_execution_authorized") is not True
        or provenance.get("replication_opened") is not False
        or telemetry.get("schema_version") != TELEMETRY_SCHEMA_VERSION
        or telemetry.get("causal_lm_logits_materialized") is not False
        or telemetry.get("raw_prompts_logits_or_hidden_states_persisted") is not False
        or telemetry.get("replication_group_count_opened") != 0
        or telemetry.get("wall_time_memory_io_storage_combined_with_flops") is not False
    ):
        raise ValueError("G5 lock, provenance, or telemetry boundary drifted")
    candidate_count = _candidate_count(expected_result)
    if (
        manifest.get("candidate_final_token_cell_count") != candidate_count
        or manifest.get("scientific_candidate_found") is not (candidate_count > 0)
    ):
        raise ValueError("G5 scientific manifest result summary drifted")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "package_id": manifest["package_id"],
        "one_shot_run_id": manifest["one_shot_run_id"],
        "record_count": EXPECTED_OBSERVATION_COUNT,
        "cell_count": EXPECTED_CELL_COUNT,
        "candidate_final_token_cell_count": candidate_count,
        "scientific_candidate_found": candidate_count > 0,
        "replication_opened": False,
        "claim_boundary": (
            "Exact inherited finite-roster G5 localization result only; no fresh-prompt "
            "generalization, scaling, allometry, mechanism, resonance, operational "
            "savings, atlas admission, or product readiness claim."
        ),
    }


def build_package(
    args: argparse.Namespace,
    *,
    model_loader: ModelLoader = load_model_runtime,
    snapshot_validator: SnapshotValidator = validate_snapshot_attestation_package,
) -> tuple[Path, bool]:
    repo_root = Path(args.repo_root).resolve()
    consumer_repo_root = Path(args.consumer_repo_root).resolve()
    protocol_path = Path(args.protocol).resolve()
    design_protocol_path = Path(args.design_protocol).resolve()
    readiness_protocol_path = Path(args.readiness_protocol).resolve()
    preflight_path = Path(args.preflight).resolve()
    attestation_contract_path = Path(args.attestation_contract).resolve()
    attestation_package = Path(args.attestation_package).resolve()
    hf_hub_cache = Path(args.hf_hub_cache).expanduser().resolve()
    output_dir = Path(args.output_dir).resolve()
    attempt_path = Path(args.attempt_receipt).resolve()
    failure_path = Path(args.failure_receipt).resolve()
    for path in (
        output_dir,
        attempt_path,
        failure_path,
        attestation_package,
        hf_hub_cache,
    ):
        assert_path_outside_repo(path, repo_root)
        assert_path_outside_repo(path, consumer_repo_root)

    binding = validate_execution_binding(
        protocol_path=protocol_path,
        design_protocol_path=design_protocol_path,
        readiness_protocol_path=readiness_protocol_path,
        preflight_path=preflight_path,
        repo_root=repo_root,
        consumer_repo_root=consumer_repo_root,
    )
    expected_paths = {
        "package_dir": output_dir,
        "attempt_receipt": attempt_path,
        "failure_receipt": failure_path,
    }
    if any(
        Path(str(binding.get(field, ""))).resolve() != expected
        for field, expected in expected_paths.items()
    ):
        raise ValueError("G5 output or receipt paths disagree with the preflight")
    if len({output_dir, attempt_path, failure_path}) != 3:
        raise ValueError("G5 output and receipt paths must be distinct")
    for receipt_path in (attempt_path, failure_path):
        try:
            receipt_path.relative_to(output_dir)
        except ValueError:
            pass
        else:
            raise ValueError("G5 attempt and failure receipts must be outside the package")
    if output_dir.exists() or attempt_path.exists() or failure_path.exists():
        raise FileExistsError("G5 output, attempt receipt, or failure receipt already exists")
    for path in (output_dir, attempt_path, failure_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    model_binding = binding["model_binding"]
    attestation_manifest = attestation_package / "package_manifest.json"
    if (
        not attestation_manifest.is_file()
        or sha256_file(attestation_manifest)
        != model_binding["attestation_manifest_sha256"]
    ):
        raise ValueError("G5 model attestation package binding drifted")
    snapshot_started = time.perf_counter()
    snapshot_validation = snapshot_validator(
        package_dir=attestation_package,
        cache_root=hf_hub_cache,
        contract=load_json(attestation_contract_path),
        contract_path=attestation_contract_path,
        consumer_repo_root=consumer_repo_root,
    )
    snapshot_seconds = _phase_seconds(snapshot_started)
    if (
        snapshot_validation.get("valid") is not True
        or snapshot_validation.get("package_id")
        != model_binding["attestation_package_id"]
        or snapshot_validation.get("exact_file_count") != 8
        or snapshot_validation.get("total_size_bytes") != 1_824_952_788
        or snapshot_validation.get("model_loaded") is not False
    ):
        raise ValueError("fresh model snapshot byte revalidation failed")

    run_id = binding["one_shot_run_id"]
    bundle = binding["design_bundle"]
    protocol_sha256 = binding["protocol_sha256"]
    measurement_lock = {
        "schema_version": LOCK_SCHEMA_VERSION,
        "one_shot_run_id": run_id,
        "protocol_id": EXECUTION_PROTOCOL_ID,
        "protocol_sha256": protocol_sha256,
        "design_protocol_id": DESIGN_PROTOCOL_ID,
        "design_protocol_sha256": sha256_file(design_protocol_path),
        "preflight_receipt_sha256": binding["receipt_sha256"],
        "producer_commit": binding["producer_commit"],
        "consumer_commit": binding["consumer_commit"],
        "opened_assignments_sha256": canonical_json_sha256(bundle["opened_assignments"]),
        "sealed_replication_assignments_sha256": canonical_json_sha256(
            bundle["sealed_assignments"]
        ),
        "measurement_cell_count": EXPECTED_CELL_COUNT,
        "opened_group_count": EXPECTED_OPENED_GROUP_COUNT,
        "observation_count": EXPECTED_OBSERVATION_COUNT,
        "source_binding_valid": True,
        "fresh_model_snapshot_byte_revalidation_passed": True,
        "model_attestation_package_id": snapshot_validation["package_id"],
        "locked_before_model_load": True,
        "authorization_consumed_on_model_load_attempt": True,
        "g4_map_refit": False,
        "g4_normalizer_refit": False,
        "replication_authorized": False,
        "retry_under_same_protocol_authorized": False,
    }
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.partial-", dir=output_dir.parent)
    )
    tokenizer: Any = None
    model: Any = None
    started_at = utc_now()
    phase_seconds: dict[str, float] = {
        "fresh_model_snapshot_byte_revalidation": snapshot_seconds
    }
    try:
        write_json(staging / PACKAGE_PATHS["measurement_lock"], measurement_lock)
        write_json_atomic_new(
            attempt_path,
            {
                "schema_version": "sno.system_resonance_g5_one_shot_attempt.v0.1",
                "one_shot_run_id": run_id,
                "protocol_sha256": protocol_sha256,
                "attempt_started_at": utc_now(),
                "authorization_consumed": True,
                "model_load_is_next_guarded_action": True,
                "replication_authorized": False,
                "retry_under_same_protocol_authorized": False,
            },
        )
        started = time.perf_counter()
        tokenizer, model = model_loader(model_binding, hf_hub_cache)
        phase_seconds["model_load"] = _phase_seconds(started)
        records, record_timings = generate_scientific_records(
            model=model,
            tokenizer=tokenizer,
            repo_root=repo_root,
            bundle=bundle,
        )
        phase_seconds.update(record_timings)
        started = time.perf_counter()
        result, cost = evaluate_record_table(
            records,
            bundle,
            result_schema_version=RESULT_SCHEMA_VERSION,
            cost_schema_version=COST_SCHEMA_VERSION,
            protocol_id=EXECUTION_PROTOCOL_ID,
            protocol_sha256=protocol_sha256,
            model_loaded=True,
            scientific_gate_evaluated=True,
            claim_classification=(
                "exact_opened_roster_g5_localization_result_no_fresh_prompt_scaling_"
                "allometry_mechanism_resonance_or_product_claim"
            ),
        )
        phase_seconds["cell_evaluation"] = _phase_seconds(started)
        checks = _build_checks(records, result, cost, measurement_lock)
        write_jsonl(staging / PACKAGE_PATHS["records"], records)
        write_json(staging / PACKAGE_PATHS["cell_results"], result)
        write_json(staging / PACKAGE_PATHS["cost_ledger"], cost)
        write_json(staging / PACKAGE_PATHS["checks"], checks)
        write_json(
            staging / PACKAGE_PATHS["provenance"],
            {
                "schema_version": "sno.system_resonance_g5_provenance.v0.1",
                "one_shot_run_id": run_id,
                "protocol_sha256": protocol_sha256,
                "consumer_binding_sha256": sha256_file(readiness_protocol_path),
                "preflight_receipt_sha256": binding["receipt_sha256"],
                "producer_commit": binding["producer_commit"],
                "consumer_commit": binding["consumer_commit"],
                "model_attestation_manifest_sha256": model_binding[
                    "attestation_manifest_sha256"
                ],
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "offline_execution": True,
                "scientific_execution_authorized": True,
                "replication_opened": False,
                "g4_map_refit": False,
            },
        )
        peak_rss, peak_rss_unit = _peak_rss()
        write_json(
            staging / PACKAGE_PATHS["telemetry"],
            {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "started_at": started_at,
                "completed_at": utc_now(),
                "phase_seconds": phase_seconds,
                "peak_rss": peak_rss,
                "peak_rss_unit": peak_rss_unit,
                "device": str(next(model.parameters()).device),
                "precision": str(next(model.parameters()).dtype),
                "generated_record_count": EXPECTED_OBSERVATION_COUNT,
                "measurement_cell_count": EXPECTED_CELL_COUNT,
                "opened_group_count": EXPECTED_OPENED_GROUP_COUNT,
                "replication_group_count_opened": 0,
                "causal_lm_logits_materialized": False,
                "raw_prompts_logits_or_hidden_states_persisted": False,
                "wall_time_memory_io_storage_combined_with_flops": False,
            },
        )
        candidate_count = _candidate_count(result)
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "package_schema_version": PACKAGE_SCHEMA_VERSION,
            "package_id": f"g5-scientific-{uuid.uuid4()}",
            "one_shot_run_id": run_id,
            "protocol_id": EXECUTION_PROTOCOL_ID,
            "protocol_sha256": protocol_sha256,
            "created_at": started_at,
            "completed_at": utc_now(),
            "artifacts": _artifact_hashes(staging),
            "record_count": EXPECTED_OBSERVATION_COUNT,
            "cell_count": EXPECTED_CELL_COUNT,
            "candidate_final_token_cell_count": candidate_count,
            "scientific_candidate_found": candidate_count > 0,
            "replication_opened": False,
            "complete": True,
            "atomic_publish": True,
            "manifest_written_last": True,
            "authorization_consumed": True,
            "retry_under_same_protocol_authorized": False,
            "evidence_stage": "E2",
            "claims_not_supported": binding["protocol"]["claims_not_supported"],
        }
        write_json(staging / "package_manifest.json", manifest)
        validation = validate_local_package(
            package_dir=staging,
            execution_protocol_path=protocol_path,
            design_protocol_path=design_protocol_path,
            consumer_repo_root=consumer_repo_root,
        )
        os.replace(staging, output_dir)
        print(json.dumps(validation, indent=2, sort_keys=True))
        return output_dir, bool(validation["scientific_candidate_found"])
    except Exception as error:
        try:
            write_json_atomic_new(
                failure_path,
                {
                    "schema_version": "sno.system_resonance_g5_execution_failure.v0.1",
                    "one_shot_run_id": run_id,
                    "protocol_sha256": protocol_sha256,
                    "failed_at": utc_now(),
                    "error_type": error.__class__.__name__,
                    "error_message": str(error),
                    "authorization_consumed": attempt_path.exists(),
                    "retry_under_same_protocol_authorized": False,
                    "atomic_package_published": False,
                    "replication_opened": False,
                    "scientific_falsifier": False,
                },
            )
        except OSError:
            pass
        raise
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        if staging.exists():
            shutil.rmtree(staging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute a future authorized one-shot Pythia 410M G5 localization run."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--consumer-repo-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--design-protocol", type=Path, required=True)
    parser.add_argument("--readiness-protocol", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--attestation-contract", type=Path, required=True)
    parser.add_argument("--attestation-package", type=Path, required=True)
    parser.add_argument("--hf-hub-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attempt-receipt", type=Path, required=True)
    parser.add_argument("--failure-receipt", type=Path, required=True)
    return parser


def validate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay-validate an existing G5 scientific package without model access."
    )
    parser.add_argument("--consumer-repo-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--design-protocol", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    _, candidate_found = build_package(build_parser().parse_args(argv))
    if not candidate_found:
        raise SystemExit(2)


def validate_main(argv: Sequence[str] | None = None) -> None:
    args = validate_parser().parse_args(argv)
    report = validate_local_package(
        package_dir=args.package_dir.resolve(),
        execution_protocol_path=args.protocol.resolve(),
        design_protocol_path=args.design_protocol.resolve(),
        consumer_repo_root=args.consumer_repo_root.resolve(),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
