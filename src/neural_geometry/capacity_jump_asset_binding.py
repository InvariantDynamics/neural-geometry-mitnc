from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.capacity_jump_analysis_runner_contract import (
    CONTRACT_CANONICAL_SHA256 as ANALYSIS_CONTRACT_SHA256,
    CONTRACT_ID as ANALYSIS_CONTRACT_ID,
    CONTRACT_PATH as ANALYSIS_CONTRACT_PATH,
)
from neural_geometry.capacity_jump_cell_universe_amendment import (
    AMENDMENT_CANONICAL_SHA256 as CELL_AMENDMENT_SHA256,
    AMENDMENT_ID as CELL_AMENDMENT_ID,
    AMENDMENT_PATH as CELL_AMENDMENT_PATH,
)
from neural_geometry.capacity_jump_preregistration import (
    PREREGISTRATION_ID,
    SPEC_CANONICAL_SHA256 as PREREGISTRATION_SHA256,
    SPEC_PATH as PREREGISTRATION_PATH,
)
from neural_geometry.capacity_jump_resource_readiness import (
    AMENDMENT_CANONICAL_SHA256 as RESOURCE_AMENDMENT_SHA256,
    AMENDMENT_ID as RESOURCE_AMENDMENT_ID,
    AMENDMENT_PATH as RESOURCE_AMENDMENT_PATH,
)
from neural_geometry.cli_validation import emit_validation_result


SCHEMA_VERSION = "sno.neural_geometry_capacity_jump_asset_binding_contract.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_asset_binding_contract_validation.v1"
)
ATTESTATION_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_synthetic_asset_attestation.v1"
)
MANIFEST_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_synthetic_asset_attestation_manifest.v1"
)
PACKAGE_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_synthetic_asset_attestation_package_validation.v1"
)
CONTRACT_ID = "neural_geometry_capacity_jump_asset_binding_contract_v1"
EVIDENCE_CLASS = "PAYLOAD_FREE_PREEXECUTION_MODEL_ASSET_BINDING_CONTRACT"
CLAIM_CLASSIFICATION = (
    "asset_identity_contract_not_cache_read_model_load_inference_or_scientific_evidence"
)
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_capacity_jump_asset_binding_contract_v1.json"
)
CONTRACT_CANONICAL_SHA256 = (
    "3e33814053b9674b18ce97427617a4eb213a7484cafe6ad182f700a5d82848d6"
)

SYNTHETIC_FIXTURE_MARKER = "SYNTHETIC_CAPACITY_JUMP_ASSET_FIXTURE_V1\n"
SYNTHETIC_FIXTURE_MARKER_FILENAME = ".synthetic-capacity-jump-asset-fixture-v1"
ATTESTATION_FILENAME = "capacity_jump_asset_attestation.json"
MANIFEST_FILENAME = "capacity_jump_asset_attestation_manifest.json"
PACKAGE_FILES = {ATTESTATION_FILENAME, MANIFEST_FILENAME}
STREAM_CHUNK_BYTES = 1024 * 1024
REAL_SNAPSHOT_ASSET_ATTESTATION_EXECUTION_ENABLED = False

MODEL_ASSET_ROSTERS: dict[str, dict[str, Any]] = {
    "pythia410m": {
        "model_id": "EleutherAI/pythia-410m-deduped",
        "revision": "c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
        "cache_repo_directory": "models--EleutherAI--pythia-410m-deduped",
        "files": [
            {"path": "config.json", "role": "model_configuration"},
            {
                "path": "model.safetensors",
                "role": "selected_model_weight_payload_1_of_1",
                "expected_size_bytes": 911373632,
            },
            {
                "path": "special_tokens_map.json",
                "role": "tokenizer_special_tokens",
            },
            {"path": "tokenizer.json", "role": "tokenizer_definition"},
            {
                "path": "tokenizer_config.json",
                "role": "tokenizer_configuration",
            },
        ],
    },
    "pythia12b": {
        "model_id": "EleutherAI/pythia-12b-deduped",
        "revision": "39c1bd94f9dbe4ebd1d191f364cb33a2e5c47707",
        "cache_repo_directory": "models--EleutherAI--pythia-12b-deduped",
        "files": [
            {"path": "config.json", "role": "model_configuration"},
            {
                "path": "pytorch_model.bin.index.json",
                "role": "selected_model_weight_index",
            },
            {
                "path": "pytorch_model-00001-of-00003.bin",
                "role": "selected_model_weight_payload_1_of_3",
                "expected_size_bytes": 9811493183,
            },
            {
                "path": "pytorch_model-00002-of-00003.bin",
                "role": "selected_model_weight_payload_2_of_3",
                "expected_size_bytes": 9925895489,
            },
            {
                "path": "pytorch_model-00003-of-00003.bin",
                "role": "selected_model_weight_payload_3_of_3",
                "expected_size_bytes": 4105939923,
            },
            {
                "path": "special_tokens_map.json",
                "role": "tokenizer_special_tokens",
            },
            {"path": "tokenizer.json", "role": "tokenizer_definition"},
            {
                "path": "tokenizer_config.json",
                "role": "tokenizer_configuration",
            },
        ],
    },
}

PROHIBITED_FIELDS = {
    "activation",
    "activations",
    "actual_decision",
    "hidden_state",
    "hidden_states",
    "logit",
    "logits",
    "metric_values",
    "model_output",
    "prompt_text",
    "raw_payload",
    "result",
    "results",
}


def require_real_snapshot_asset_attestation_integration() -> None:
    if REAL_SNAPSHOT_ASSET_ATTESTATION_EXECUTION_ENABLED is not True:
        raise PermissionError(
            "capacity-jump load and live execution remain blocked until an "
            "authority-bearing real-snapshot asset attestation is implemented "
            "and bound"
        )


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(STREAM_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _stable_identity(metadata: os.stat_result) -> dict[str, int]:
    return {
        "device": metadata.st_dev,
        "inode": metadata.st_ino,
        "size_bytes": metadata.st_size,
        "mtime_ns": metadata.st_mtime_ns,
        "ctime_ns": metadata.st_ctime_ns,
    }


def _stream_sha256_with_stable_identity(path: Path) -> tuple[str, dict[str, int]]:
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"asset target is not a regular file: {path.name}")
    digest = _sha256_file(path)
    after = path.stat(follow_symlinks=False)
    before_identity = _stable_identity(before)
    after_identity = _stable_identity(after)
    if before_identity != after_identity:
        raise ValueError(f"asset changed while being stream hashed: {path.name}")
    return digest, after_identity


def _upstream_bindings() -> dict[str, dict[str, str]]:
    return {
        "preregistration": {
            "path": str(PREREGISTRATION_PATH),
            "artifact_id": PREREGISTRATION_ID,
            "canonical_sha256": PREREGISTRATION_SHA256,
        },
        "analysis_runner_contract": {
            "path": str(ANALYSIS_CONTRACT_PATH),
            "artifact_id": ANALYSIS_CONTRACT_ID,
            "canonical_sha256": ANALYSIS_CONTRACT_SHA256,
        },
        "resource_readiness_amendment": {
            "path": str(RESOURCE_AMENDMENT_PATH),
            "artifact_id": RESOURCE_AMENDMENT_ID,
            "canonical_sha256": RESOURCE_AMENDMENT_SHA256,
        },
        "cell_universe_amendment": {
            "path": str(CELL_AMENDMENT_PATH),
            "artifact_id": CELL_AMENDMENT_ID,
            "canonical_sha256": CELL_AMENDMENT_SHA256,
        },
    }


def build_capacity_jump_asset_binding_contract(
    *,
    preregistration: dict[str, Any],
    analysis_contract: dict[str, Any],
    resource_amendment: dict[str, Any],
    cell_amendment: dict[str, Any],
) -> dict[str, Any]:
    observed = {
        "preregistration": canonical_json_sha256(preregistration),
        "analysis_runner_contract": canonical_json_sha256(analysis_contract),
        "resource_readiness_amendment": canonical_json_sha256(resource_amendment),
        "cell_universe_amendment": canonical_json_sha256(cell_amendment),
    }
    expected = {
        role: binding["canonical_sha256"]
        for role, binding in _upstream_bindings().items()
    }
    if observed != expected:
        drifted = sorted(role for role in expected if observed[role] != expected[role])
        raise ValueError(f"asset-binding upstream digest drift: {','.join(drifted)}")

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_bindings": _upstream_bindings(),
        "asset_roster_contract": {
            "model_order": ["pythia410m", "pythia12b"],
            "models": deepcopy(MODEL_ASSET_ROSTERS),
            "roster_semantics": (
                "exact_selected_runtime_asset_roster_not_complete_repository_snapshot"
            ),
            "unlisted_snapshot_entries_read_or_attested": False,
            "model_id_revision_or_role_substitution": "forbidden",
            "model_asset_sha256_values_frozen_in_contract": False,
            "null_or_placeholder_model_asset_hashes_permitted": False,
        },
        "byte_attestation_schema": {
            "schema_version": ATTESTATION_SCHEMA_VERSION,
            "synthetic_only": True,
            "model_row_required_fields": [
                "model_key",
                "model_id",
                "revision",
                "files",
                "exact_file_count",
                "roster_sha256",
            ],
            "file_row_required_fields": [
                "path",
                "role",
                "storage",
                "blob_id",
                "blob_id_kind",
                "size_bytes",
                "sha256",
                "stable_identity",
                "stable_identity_while_hashed",
                "symlink_identity",
                "symlink_target_text",
                "symlink_identity_while_hashed",
                "symlink_target_beneath_model_blobs_directory",
                "lfs_content_address_matches_stream_sha256",
            ],
            "hash_algorithm": "sha256",
            "stream_chunk_bytes": STREAM_CHUNK_BYTES,
            "stable_identity_fields": [
                "device",
                "inode",
                "size_bytes",
                "mtime_ns",
                "ctime_ns",
            ],
            "asset_hash_value_source": "future_outside_git_attestation_only",
            "asset_hash_value_committed_here": False,
        },
        "filesystem_integrity_contract": {
            "snapshot_root_must_be_real_directory": True,
            "blobs_root_must_be_real_directory": True,
            "roster_entry_must_be_symlink": True,
            "resolved_target_must_be_regular_file": True,
            "resolved_target_must_be_beneath_same_model_blobs_root": True,
            "blob_id_is_classified": True,
            "lfs_blob_id_must_equal_streamed_content_sha256": True,
            "git_object_id_is_not_treated_as_content_hash": True,
            "file_identity_checked_before_and_after_streaming_hash": True,
            "symlink_identity_and_target_checked_before_and_after_hash": True,
            "cross_model_blob_root_binding": "forbidden",
            "path_traversal_or_absolute_roster_path": "forbidden",
        },
        "package_contract": {
            "location": "outside_git",
            "exact_file_set": sorted(PACKAGE_FILES),
            "attestation_path": ATTESTATION_FILENAME,
            "manifest_path": MANIFEST_FILENAME,
            "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
            "package_symlinks": "forbidden",
            "manifest_written_last": True,
            "manifest_binds_attestation_sha256_and_size": True,
            "raw_model_bytes_copied_into_package": False,
            "prompt_activation_logit_or_metric_payloads_permitted": False,
        },
        "synthetic_conformance_contract": {
            "fixture_marker_filename": SYNTHETIC_FIXTURE_MARKER_FILENAME,
            "fixture_marker_content": SYNTHETIC_FIXTURE_MARKER.rstrip("\n"),
            "fake_snapshot_bytes_only": True,
            "fixture_provenance_control": "caller_marker_and_exact_synthetic_layout",
            "real_cache_exclusion_cryptographically_verifiable": False,
            "synthetic_receipt_must_not_claim_real_cache_exclusion": True,
            "synthetic_attestation_package_build_permitted": True,
            "synthetic_package_validation_permitted": True,
            "synthetic_receipt_is_asset_or_scientific_evidence": False,
        },
        "execution_boundary": {
            "contract_authority": False,
            "contract_only": True,
            "real_model_cache_read_authorized": False,
            "real_snapshot_byte_attestation_authorized": False,
            "hardware_memory_read_authorized": False,
            "network_access_authorized": False,
            "model_load_authorized": False,
            "tokenizer_instantiation_authorized": False,
            "weight_deserialization_authorized": False,
            "model_inference_authorized": False,
            "payload_generation_authorized": False,
            "metric_execution_authorized": False,
            "capacity_one_shot_authorized": False,
            "synthetic_fake_snapshot_conformance_authorized": True,
            "stage2g_role_reopened": False,
            "next_authorized_artifact": (
                "payload_free_governance_wiring_and_synthetic_conformance_only"
            ),
        },
        "limitations": [
            "this contract commits no model-asset byte hashes",
            "synthetic hashes attest only synthetic fake-snapshot bytes outside Git",
            "passing synthetic conformance does not attest either real model snapshot",
            "real cache reads require a separate authority-bearing artifact",
            "asset identity does not establish loadability, inference validity, a pocket, or a capacity-conditioned effect",
        ],
    }


def validate_capacity_jump_asset_binding_contract(
    payload: dict[str, Any],
    *,
    preregistration: dict[str, Any],
    analysis_contract: dict[str, Any],
    resource_amendment: dict[str, Any],
    cell_amendment: dict[str, Any],
) -> dict[str, Any]:
    expected = build_capacity_jump_asset_binding_contract(
        preregistration=preregistration,
        analysis_contract=analysis_contract,
        resource_amendment=resource_amendment,
        cell_amendment=cell_amendment,
    )
    errors: list[str] = []
    if PROHIBITED_FIELDS.intersection(_iter_field_names(payload)):
        errors.append("asset_binding_contract_contains_result_or_payload_fields")
    if payload.get("upstream_bindings") != expected["upstream_bindings"]:
        errors.append("asset_binding_upstream_bindings_mismatch")
    if payload.get("asset_roster_contract") != expected["asset_roster_contract"]:
        errors.append("asset_binding_roster_mismatch")
    if payload.get("byte_attestation_schema") != expected["byte_attestation_schema"]:
        errors.append("asset_binding_attestation_schema_mismatch")
    if payload.get("filesystem_integrity_contract") != expected[
        "filesystem_integrity_contract"
    ]:
        errors.append("asset_binding_filesystem_integrity_mismatch")
    if payload.get("package_contract") != expected["package_contract"]:
        errors.append("asset_binding_package_contract_mismatch")
    if payload.get("execution_boundary") != expected["execution_boundary"]:
        errors.append("asset_binding_execution_boundary_mismatch")
    if payload != expected:
        errors.append("asset_binding_contract_does_not_match_frozen_builder")
    digest = canonical_json_sha256(payload)
    if digest != CONTRACT_CANONICAL_SHA256:
        errors.append("asset_binding_contract_canonical_sha256_mismatch")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "contract_id": payload.get("contract_id"),
        "canonical_sha256": digest,
        "model_count": len(MODEL_ASSET_ROSTERS),
        "roster_file_count": sum(
            len(model["files"]) for model in MODEL_ASSET_ROSTERS.values()
        ),
        "contract_authority": False,
        "real_model_cache_read": False,
        "model_loaded": False,
        "model_inference_used": False,
        "capacity_one_shot_authorized": False,
        "synthetic_conformance_only": True,
        "scientific_claim_ready": False,
    }


def _require_synthetic_fixture_root(fixture_root: Path) -> Path:
    declared = fixture_root.expanduser()
    resolved = declared.resolve()
    if declared.is_symlink() or not resolved.is_dir():
        raise ValueError("synthetic fixture root is missing or symlinked")
    marker = resolved / SYNTHETIC_FIXTURE_MARKER_FILENAME
    if marker.is_symlink() or not marker.is_file():
        raise ValueError("synthetic fixture marker is missing or symlinked")
    if marker.read_text(encoding="utf-8") != SYNTHETIC_FIXTURE_MARKER:
        raise ValueError("synthetic fixture marker content mismatch")
    return resolved


def _model_snapshot_roots(
    fixture_root: Path, model_contract: Mapping[str, Any]
) -> tuple[Path, Path]:
    cache_root = fixture_root / "cache"
    model_cache_root = cache_root / str(model_contract["cache_repo_directory"])
    snapshots_root = model_cache_root / "snapshots"
    snapshot_root = snapshots_root / str(model_contract["revision"])
    blobs_root = model_cache_root / "blobs"
    for path, label in (
        (cache_root, "cache"),
        (model_cache_root, "model cache"),
        (snapshots_root, "snapshots"),
        (snapshot_root, "snapshot"),
        (blobs_root, "blobs"),
    ):
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"synthetic {label} directory is missing or symlinked")
        try:
            path.resolve().relative_to(fixture_root)
        except ValueError as exc:
            raise ValueError(f"synthetic {label} directory escapes fixture root") from exc
    return snapshot_root.resolve(), blobs_root.resolve()


def _attest_synthetic_model(
    fixture_root: Path, model_key: str, model_contract: Mapping[str, Any]
) -> dict[str, Any]:
    snapshot_root, blobs_root = _model_snapshot_roots(fixture_root, model_contract)
    files: list[dict[str, Any]] = []
    seen_targets: set[Path] = set()
    for expected in model_contract["files"]:
        relative = str(expected["path"])
        roster_path = Path(relative)
        if roster_path.is_absolute() or ".." in roster_path.parts:
            raise ValueError(f"invalid roster path: {relative}")
        link = snapshot_root / roster_path
        if not link.is_symlink():
            raise ValueError(f"synthetic snapshot roster entry is not a symlink: {relative}")
        link_before = link.lstat()
        link_target_before = os.readlink(link)
        target = link.resolve(strict=True)
        try:
            target.relative_to(blobs_root)
        except ValueError as exc:
            raise ValueError(f"synthetic snapshot symlink escapes blobs root: {relative}") from exc
        if target in seen_targets:
            raise ValueError(f"synthetic snapshot roles share one blob target: {relative}")
        seen_targets.add(target)
        digest, identity = _stream_sha256_with_stable_identity(target)
        link_after = link.lstat()
        link_target_after = os.readlink(link)
        link_identity = _stable_identity(link_before)
        if (
            link_identity != _stable_identity(link_after)
            or link_target_before != link_target_after
            or link.resolve(strict=True) != target
        ):
            raise ValueError(f"synthetic snapshot symlink changed while hashing: {relative}")
        blob_id = target.name
        is_sha256_blob = _is_sha256(blob_id)
        if is_sha256_blob and blob_id != digest:
            raise ValueError(
                f"synthetic LFS blob identifier does not match streamed SHA-256: {relative}"
            )
        expected_size = expected.get("expected_size_bytes")
        # Synthetic files intentionally do not impersonate multi-gigabyte production assets.
        # Production size bindings remain schema assertions for a future authorized attestor.
        row = {
            "path": relative,
            "role": expected["role"],
            "storage": "synthetic_huggingface_cache_symlink",
            "blob_id": blob_id,
            "blob_id_kind": "lfs_sha256" if is_sha256_blob else "git_object_id",
            "size_bytes": identity["size_bytes"],
            "sha256": digest,
            "stable_identity": identity,
            "stable_identity_while_hashed": True,
            "symlink_identity": link_identity,
            "symlink_target_text": link_target_before,
            "symlink_identity_while_hashed": True,
            "symlink_target_beneath_model_blobs_directory": True,
            "lfs_content_address_matches_stream_sha256": (
                True if is_sha256_blob else None
            ),
        }
        if expected_size is not None:
            row["production_expected_size_bytes"] = expected_size
            row["synthetic_size_substitution"] = True
        files.append(row)
    return {
        "model_key": model_key,
        "model_id": model_contract["model_id"],
        "revision": model_contract["revision"],
        "files": files,
        "exact_file_count": len(files),
        "roster_sha256": canonical_json_sha256({"files": files}),
    }


def build_synthetic_asset_attestation(
    *, contract: dict[str, Any], fixture_root: Path
) -> dict[str, Any]:
    if contract != build_capacity_jump_asset_binding_contract_from_repo_shape(contract):
        raise ValueError("synthetic attestation requires the exact frozen asset-binding contract")
    root = _require_synthetic_fixture_root(fixture_root)
    model_order = contract["asset_roster_contract"]["model_order"]
    models = contract["asset_roster_contract"]["models"]
    rows = [_attest_synthetic_model(root, key, models[key]) for key in model_order]
    return {
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "evidence_class": "SYNTHETIC_FAKE_SNAPSHOT_ASSET_ATTESTATION_CONFORMANCE",
        "claim_classification": (
            "synthetic_byte_attestation_not_real_asset_model_or_scientific_evidence"
        ),
        "synthetic_only": True,
        "models": rows,
        "all_rosters_exact": True,
        "all_files_stream_hashed": True,
        "all_file_identities_stable": True,
        "all_symlink_identities_stable": True,
        "all_symlinks_contained": True,
        "all_lfs_content_addresses_matched": True,
        "fixture_provenance": "caller_declared_synthetic_marker_only",
        "real_model_cache_read": None,
        "real_model_cache_read_claimed": False,
        "model_loaded": False,
        "weights_deserialized": False,
        "tokenizer_instantiated": False,
        "model_inference_used": False,
        "capacity_one_shot_authorized": False,
        "scientific_claim_ready": False,
    }


def build_capacity_jump_asset_binding_contract_from_repo_shape(
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Return the frozen shape without reading upstream files or a model cache.

    Package helpers use this equality guard after the committed contract has already
    been validated by the payload-free contract validator.
    """
    if canonical_json_sha256(contract) != CONTRACT_CANONICAL_SHA256:
        raise ValueError("asset-binding contract shape mismatch")
    return contract


def _validate_attestation_shape(
    attestation: dict[str, Any], *, contract: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    expected_models = contract["asset_roster_contract"]["models"]
    model_order = contract["asset_roster_contract"]["model_order"]
    rows = attestation.get("models")
    if not isinstance(rows, list):
        return ["synthetic_attestation_model_order_mismatch"]
    observed_model_order = [
        row.get("model_key") if isinstance(row, dict) else None for row in rows
    ]
    if observed_model_order != model_order:
        errors.append("synthetic_attestation_model_order_mismatch")
    for row in rows:
        if not isinstance(row, dict):
            errors.append("synthetic_attestation_model_row_not_object")
            continue
        key = row.get("model_key")
        if key not in expected_models:
            errors.append("synthetic_attestation_unknown_model_key")
            continue
        expected_model = expected_models[str(key)]
        if (
            row.get("model_id") != expected_model["model_id"]
            or row.get("revision") != expected_model["revision"]
        ):
            errors.append(f"{key}_synthetic_attestation_identity_mismatch")
        file_rows = row.get("files")
        if not isinstance(file_rows, list):
            errors.append(f"{key}_synthetic_attestation_files_missing")
            continue
        expected_pairs = [(item["path"], item["role"]) for item in expected_model["files"]]
        observed_pairs = [
            (item.get("path"), item.get("role"))
            if isinstance(item, dict)
            else (None, None)
            for item in file_rows
        ]
        if observed_pairs != expected_pairs:
            errors.append(f"{key}_synthetic_attestation_roster_mismatch")
        if row.get("exact_file_count") != len(expected_pairs):
            errors.append(f"{key}_synthetic_attestation_file_count_mismatch")
        if row.get("roster_sha256") != canonical_json_sha256({"files": file_rows}):
            errors.append(f"{key}_synthetic_attestation_roster_sha256_mismatch")
        for item in file_rows:
            if not isinstance(item, dict):
                errors.append(f"{key}_synthetic_attestation_file_row_not_object")
                continue
            if not _is_sha256(item.get("sha256")):
                errors.append(f"{key}_synthetic_attestation_invalid_sha256")
            for identity_field in ("stable_identity", "symlink_identity"):
                identity = item.get(identity_field)
                if not isinstance(identity, dict) or set(identity) != {
                    "device",
                    "inode",
                    "size_bytes",
                    "mtime_ns",
                    "ctime_ns",
                }:
                    errors.append(
                        f"{key}_synthetic_attestation_{identity_field}_mismatch"
                    )
            if not isinstance(item.get("symlink_target_text"), str):
                errors.append(f"{key}_synthetic_attestation_symlink_target_mismatch")
            for field in (
                "stable_identity_while_hashed",
                "symlink_identity_while_hashed",
                "symlink_target_beneath_model_blobs_directory",
            ):
                if item.get(field) is not True:
                    errors.append(f"{key}_synthetic_attestation_integrity_flag_mismatch:{field}")
            blob_id = item.get("blob_id")
            blob_kind = item.get("blob_id_kind")
            lfs_match = item.get("lfs_content_address_matches_stream_sha256")
            if blob_kind == "lfs_sha256":
                if not _is_sha256(blob_id) or lfs_match is not True:
                    errors.append(f"{key}_synthetic_attestation_lfs_binding_mismatch")
            elif blob_kind == "git_object_id":
                if not isinstance(blob_id, str) or not blob_id or lfs_match is not None:
                    errors.append(f"{key}_synthetic_attestation_git_blob_binding_mismatch")
            else:
                errors.append(f"{key}_synthetic_attestation_blob_kind_mismatch")
    for field, expected in {
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "synthetic_only": True,
        "all_rosters_exact": True,
        "all_files_stream_hashed": True,
        "all_file_identities_stable": True,
        "all_symlink_identities_stable": True,
        "all_symlinks_contained": True,
        "all_lfs_content_addresses_matched": True,
        "fixture_provenance": "caller_declared_synthetic_marker_only",
        "real_model_cache_read": None,
        "real_model_cache_read_claimed": False,
        "model_loaded": False,
        "weights_deserialized": False,
        "tokenizer_instantiated": False,
        "model_inference_used": False,
        "capacity_one_shot_authorized": False,
        "scientific_claim_ready": False,
    }.items():
        if attestation.get(field) != expected:
            errors.append(f"synthetic_attestation_boundary_mismatch:{field}")
    return errors


def write_synthetic_asset_attestation_package(
    *,
    contract: dict[str, Any],
    fixture_root: Path,
    output_dir: Path,
    repo_root: Path,
) -> Path:
    assert_path_outside_repo(output_dir, repo_root)
    declared = output_dir.expanduser()
    if declared.exists() or declared.is_symlink():
        raise FileExistsError(f"refuse to overwrite synthetic package: {declared}")
    attestation = build_synthetic_asset_attestation(
        contract=contract, fixture_root=fixture_root
    )
    declared.mkdir(parents=True)
    attestation_path = declared / ATTESTATION_FILENAME
    write_json_object(attestation_path, attestation)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "exact_file_set": sorted(PACKAGE_FILES),
        "attestation": {
            "path": ATTESTATION_FILENAME,
            "sha256": _sha256_file(attestation_path),
            "size_bytes": attestation_path.stat().st_size,
        },
        "synthetic_only": True,
        "outside_git": True,
        "manifest_written_last": True,
        "fixture_provenance": "caller_declared_synthetic_marker_only",
        "real_model_cache_read": None,
        "real_model_cache_read_claimed": False,
        "model_loaded": False,
        "model_inference_used": False,
        "capacity_one_shot_authorized": False,
        "scientific_claim_ready": False,
    }
    write_json_object(declared / MANIFEST_FILENAME, manifest)
    return declared


def _package_symlinks(package_dir: Path) -> list[str]:
    found: list[str] = []
    for root, directory_names, file_names in os.walk(package_dir, followlinks=False):
        root_path = Path(root)
        for name in (*directory_names, *file_names):
            path = root_path / name
            if path.is_symlink():
                found.append(path.relative_to(package_dir).as_posix())
    return sorted(found)


def validate_synthetic_asset_attestation_package(
    *,
    contract: dict[str, Any],
    fixture_root: Path,
    package_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        assert_path_outside_repo(package_dir, repo_root)
    except RuntimeError:
        errors.append("synthetic_asset_package_must_be_outside_git")
    declared = package_dir.expanduser()
    resolved = declared.resolve()
    if declared.is_symlink() or not resolved.is_dir():
        errors.append("synthetic_asset_package_missing_or_symlinked")
    elif _package_symlinks(resolved):
        errors.append("synthetic_asset_package_contains_symlink")
    observed_files = (
        {
            path.relative_to(resolved).as_posix()
            for path in resolved.rglob("*")
            if path.is_file()
        }
        if resolved.is_dir()
        else set()
    )
    if observed_files != PACKAGE_FILES:
        errors.append("synthetic_asset_package_file_set_mismatch")
    attestation: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    payloads_loaded = False
    if not errors:
        try:
            attestation = load_json_object(resolved / ATTESTATION_FILENAME)
            manifest = load_json_object(resolved / MANIFEST_FILENAME)
            payloads_loaded = True
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"synthetic_asset_package_load_error:{type(exc).__name__}")
    if payloads_loaded:
        errors.extend(_validate_attestation_shape(attestation, contract=contract))
        try:
            recomputed = build_synthetic_asset_attestation(
                contract=contract, fixture_root=fixture_root
            )
        except (OSError, ValueError) as exc:
            errors.append(f"synthetic_asset_recomputation_error:{type(exc).__name__}:{exc}")
        else:
            if attestation != recomputed:
                errors.append("synthetic_asset_attestation_does_not_match_live_fake_snapshot")
    if payloads_loaded:
        attestation_path = resolved / ATTESTATION_FILENAME
        expected_manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "contract_id": CONTRACT_ID,
            "contract_canonical_sha256": canonical_json_sha256(contract),
            "exact_file_set": sorted(PACKAGE_FILES),
            "attestation": {
                "path": ATTESTATION_FILENAME,
                "sha256": _sha256_file(attestation_path),
                "size_bytes": attestation_path.stat().st_size,
            },
            "synthetic_only": True,
            "outside_git": True,
            "manifest_written_last": True,
            "fixture_provenance": "caller_declared_synthetic_marker_only",
            "real_model_cache_read": None,
            "real_model_cache_read_claimed": False,
            "model_loaded": False,
            "model_inference_used": False,
            "capacity_one_shot_authorized": False,
            "scientific_claim_ready": False,
        }
        if manifest != expected_manifest:
            errors.append("synthetic_asset_package_manifest_mismatch")
        elif (resolved / MANIFEST_FILENAME).stat().st_mtime_ns < attestation_path.stat().st_mtime_ns:
            errors.append("synthetic_asset_package_manifest_not_written_last")
    return {
        "schema_version": PACKAGE_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "synthetic_only": True,
        "contract_authority": False,
        "fixture_provenance": "caller_declared_synthetic_marker_only",
        "real_model_cache_read": None,
        "real_model_cache_read_claimed": False,
        "model_loaded": False,
        "model_inference_used": False,
        "capacity_one_shot_authorized": False,
        "scientific_claim_ready": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free capacity-jump asset-binding contract."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    try:
        report = validate_capacity_jump_asset_binding_contract(
            load_json_object(root / args.contract),
            preregistration=load_json_object(root / PREREGISTRATION_PATH),
            analysis_contract=load_json_object(root / ANALYSIS_CONTRACT_PATH),
            resource_amendment=load_json_object(root / RESOURCE_AMENDMENT_PATH),
            cell_amendment=load_json_object(root / CELL_AMENDMENT_PATH),
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        report = {
            "schema_version": VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": [f"asset_binding_contract_validation_error:{type(exc).__name__}:{exc}"],
            "contract_authority": False,
            "real_model_cache_read": False,
            "model_loaded": False,
            "model_inference_used": False,
            "capacity_one_shot_authorized": False,
            "synthetic_conformance_only": True,
            "scientific_claim_ready": False,
        }
    emit_validation_result(report)


if __name__ == "__main__":
    main()
