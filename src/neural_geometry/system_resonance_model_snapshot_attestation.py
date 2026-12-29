"""Build a byte-complete, read-only model snapshot attestation package.

The attestor streams cached files as opaque bytes and asks the official
Hugging Face cache verifier to check the exact frozen revision.  It cannot
deserialize weights, instantiate a tokenizer, run inference, or access G4
records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


CONTRACT_SCHEMA_VERSION = "neural-model-snapshot-attestation.v0.1"
EXPECTED_CONTRACT_SHA256 = (
    "3ca6bc4f9e411a943704d6547352f31c6a2e0c1b8bca702400f19687d8252f5a"
)
PACKAGE_SCHEMA_VERSION = "sno.system_resonance_model_snapshot_attestation_package.v0.1"
MANIFEST_SCHEMA_VERSION = "sno.system_resonance_model_snapshot_attestation_manifest.v0.1"
ATTESTATION_SCHEMA_VERSION = "sno.system_resonance_model_snapshot_attestation.v0.1"
VERIFICATION_SCHEMA_VERSION = "sno.huggingface_cache_verification_receipt.v0.1"
CHECKS_SCHEMA_VERSION = "sno.system_resonance_model_snapshot_attestation_checks.v0.1"
TELEMETRY_SCHEMA_VERSION = "sno.system_resonance_model_snapshot_attestation_telemetry.v0.1"
VALIDATION_SCHEMA_VERSION = "sno.system_resonance_model_snapshot_attestation_validation.v0.1"

PACKAGE_PATHS = {
    "snapshot_attestation": "snapshot/attestation.json",
    "official_verification": "verification/huggingface_cache_verify.json",
    "checks": "conformance/checks.json",
    "telemetry": "operations/telemetry.json",
}
EXPECTED_PROTOCOL_BINDINGS = {
    "base_trial": (
        "pythia410m-g4-affine-ridge-shortcut-trial.v0.1",
        "protocols/neural-geometry-pythia410m-affine-ridge-shortcut-trial.v0.1.json",
        "70d6c86fa7a418b7cabd9c66f8405b89b026164f6a19d794ab5a18495faf90bb",
    ),
    "cost_policy": (
        "pythia410m-g4-affine-ridge-shortcut-trial.v0.2",
        "protocols/neural-geometry-pythia410m-affine-ridge-shortcut-trial.v0.2.json",
        "5c9520d3935b94dda7f980a1dfe2cbfe8bc4e55ab379c3fee05d8de5bb9215f5",
    ),
    "runner_conformance": (
        "pythia410m-g4-affine-ridge-runner-conformance.v0.1",
        "protocols/neural-geometry-pythia410m-g4-runner-conformance.v0.1.json",
        "f4d70935d53781316073a3c4921f16d0c174a699fb5c9eb223db1a2b213bacff",
    ),
}
EXPECTED_SNAPSHOT_FILES = {
    ".gitattributes": "repository_metadata",
    "README.md": "model_card",
    "config.json": "model_configuration",
    "model.safetensors": "model_weights_safetensors",
    "pytorch_model.bin": "model_weights_pytorch",
    "special_tokens_map.json": "tokenizer_special_tokens",
    "tokenizer.json": "tokenizer_definition",
    "tokenizer_config.json": "tokenizer_configuration",
}
REQUIRED_CHECK_IDS = [
    "protocol-bindings",
    "exact-snapshot-roster",
    "cache-symlink-containment",
    "complete-streaming-sha256",
    "stable-file-identity",
    "lfs-content-address-match",
    "official-hub-verification",
    "exact-complete-package",
    "no-model-deserialization",
    "no-g4-data-access",
    "telemetry-separation",
]

OfficialVerifier = Callable[[Path, Mapping[str, Any], str], dict[str, Any]]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_json_atomic_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"refuse to overwrite output: {path}")
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _inside(root: Path, relative: str, label: str) -> Path:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} escapes its declared root") from error
    return candidate


def assert_path_outside_repo(path: Path, repo_root: Path) -> None:
    try:
        path.resolve().relative_to(repo_root.resolve())
    except ValueError:
        return
    raise ValueError(f"output must be outside Git repository: {repo_root}")


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise ValueError(f"{label} keys drifted")


def validate_contract(
    contract: Mapping[str, Any],
    *,
    contract_path: Path,
    consumer_repo_root: Path,
) -> dict[str, Any]:
    contract_sha = sha256_file(contract_path)
    if contract_sha != EXPECTED_CONTRACT_SHA256:
        raise ValueError("model snapshot attestation contract hash drifted")
    if (
        contract.get("schema_version") != CONTRACT_SCHEMA_VERSION
        or contract.get("contract_id")
        != "pythia410m-g4-model-snapshot-attestation.v0.1"
        or contract.get("contract_status") != "preregistered_read_only_attestation"
        or contract.get("evidence_stage") != "E1"
        or contract.get("evidence_stage_ceiling") != "E1"
        or contract.get("claim_classification")
        != "model_snapshot_byte_identity_and_provenance_only_not_model_behavior_or_reducibility_evidence"
    ):
        raise ValueError("model snapshot attestation identity or claim boundary drifted")

    bindings = contract.get("protocol_bindings")
    if not isinstance(bindings, Mapping) or set(bindings) != set(EXPECTED_PROTOCOL_BINDINGS):
        raise ValueError("protocol binding set drifted")
    for role, expected in EXPECTED_PROTOCOL_BINDINGS.items():
        item = bindings.get(role)
        if not isinstance(item, Mapping):
            raise TypeError(f"protocol binding is not an object: {role}")
        observed = (item.get("protocol_id"), item.get("path"), item.get("sha256"))
        if observed != expected:
            raise ValueError(f"protocol binding drifted: {role}")
        source = _inside(consumer_repo_root, expected[1], f"protocol binding {role}")
        if not source.is_file() or sha256_file(source) != expected[2]:
            raise ValueError(f"protocol source hash mismatch: {role}")

    identity = contract.get("snapshot_identity")
    if not isinstance(identity, Mapping):
        raise TypeError("snapshot identity must be an object")
    if (
        identity.get("provider") != "huggingface_hub"
        or identity.get("repo_type") != "model"
        or identity.get("repo_id") != "EleutherAI/pythia-410m-deduped"
        or identity.get("revision") != "c4fc8d586d62df497f1f9b69d66d3ca419992d3e"
        or identity.get("cache_repo_directory")
        != "models--EleutherAI--pythia-410m-deduped"
    ):
        raise ValueError("snapshot identity drifted")
    exact_files = identity.get("exact_files")
    if not isinstance(exact_files, list) or {
        row.get("path"): row.get("role")
        for row in exact_files
        if isinstance(row, Mapping)
    } != EXPECTED_SNAPSHOT_FILES:
        raise ValueError("snapshot file contract drifted")

    boundary = contract.get("attestation_boundary")
    if not isinstance(boundary, Mapping):
        raise TypeError("attestation boundary must be an object")
    if boundary.get("cached_snapshot_byte_reads_authorized") is not True:
        raise ValueError("cached byte reads are not authorized")
    if boundary.get("network_metadata_verification_authorized") is not True:
        raise ValueError("official metadata verification is not authorized")
    forbidden = {
        "model_load_authorized",
        "weight_deserialization_authorized",
        "tokenizer_instantiation_authorized",
        "inference_authorized",
        "g4_record_generation_authorized",
        "shortcut_training_authorized",
        "primary_or_replication_access_authorized",
    }
    if any(boundary.get(key) is not False for key in forbidden):
        raise ValueError("attestation contract crossed a model or G4 boundary")

    verification = contract.get("official_verification_contract")
    if not isinstance(verification, Mapping) or (
        verification.get("verifier") != "huggingface_hub_cli"
        or verification.get("command") != "hf cache verify"
        or verification.get("output_format") != "json"
        or verification.get("fail_on_missing_files") is not True
        or verification.get("fail_on_extra_files") is not True
        or verification.get("expected_checked_file_count") != 8
        or verification.get("rerun_by_independent_consumer") is not True
    ):
        raise ValueError("official verification contract drifted")

    package = contract.get("package_contract")
    if not isinstance(package, Mapping):
        raise TypeError("package contract must be an object")
    if package.get("artifacts") != PACKAGE_PATHS:
        raise ValueError("package artifact paths drifted")
    if package.get("manifest_path") != "package_manifest.json":
        raise ValueError("package manifest path drifted")
    if package.get("required_check_ids") != REQUIRED_CHECK_IDS:
        raise ValueError("required attestation checks drifted")
    readiness = contract.get("execution_readiness")
    if not isinstance(readiness, Mapping) or (
        readiness.get("model_snapshot_byte_attestation_authorized") is not True
        or readiness.get("g4_execution_authorized") is not False
    ):
        raise ValueError("execution readiness boundary drifted")
    return {"valid": True, "contract_sha256": contract_sha}


def run_huggingface_verifier(
    cache_root: Path,
    contract: Mapping[str, Any],
    executable: str = "hf",
) -> dict[str, Any]:
    identity = contract["snapshot_identity"]
    command = [
        executable,
        "cache",
        "verify",
        identity["repo_id"],
        "--revision",
        identity["revision"],
        "--cache-dir",
        str(cache_root),
        "--fail-on-missing-files",
        "--fail-on-extra-files",
        "--format",
        "json",
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise ValueError(f"official Hugging Face cache verification failed: {detail}")
    try:
        raw = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise ValueError("official Hugging Face verifier did not return JSON") from error
    snapshot_root = (
        cache_root
        / identity["cache_repo_directory"]
        / "snapshots"
        / identity["revision"]
    ).resolve()
    if (
        not isinstance(raw, Mapping)
        or raw.get("repo_id") != identity["repo_id"]
        or raw.get("repo_type") != identity["repo_type"]
        or raw.get("checked")
        != contract["official_verification_contract"]["expected_checked_file_count"]
        or Path(str(raw.get("path", ""))).resolve() != snapshot_root
    ):
        raise ValueError("official Hugging Face verification result drifted")
    version_run = subprocess.run(
        [executable, "--version"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    version = version_run.stdout.strip() if version_run.returncode == 0 else "unavailable"
    return {
        "schema_version": VERIFICATION_SCHEMA_VERSION,
        "status": "pass",
        "verifier": "huggingface_hub_cli",
        "verifier_version": version,
        "repo_type": identity["repo_type"],
        "repo_id": identity["repo_id"],
        "revision": identity["revision"],
        "checked_file_count": raw["checked"],
        "fail_on_missing_files": True,
        "fail_on_extra_files": True,
        "command_template": "hf cache verify <REPO_ID> --revision <REVISION> --cache-dir <CACHE_ROOT> --fail-on-missing-files --fail-on-extra-files --format json",
        "raw_stdout_sha256": hashlib.sha256(completed.stdout.encode()).hexdigest(),
        "cache_path_persisted": False,
    }


def inspect_snapshot(cache_root: Path, contract: Mapping[str, Any]) -> dict[str, Any]:
    identity = contract["snapshot_identity"]
    model_cache_root = (cache_root / identity["cache_repo_directory"]).resolve()
    snapshot_root = model_cache_root / "snapshots" / identity["revision"]
    blobs_root = (model_cache_root / "blobs").resolve()
    if not snapshot_root.is_dir() or snapshot_root.is_symlink():
        raise ValueError("declared snapshot directory is missing or symlinked")
    if not blobs_root.is_dir() or blobs_root.is_symlink():
        raise ValueError("declared cache blobs directory is missing or symlinked")
    observed_names = {path.name for path in snapshot_root.iterdir()}
    if observed_names != set(EXPECTED_SNAPSHOT_FILES):
        raise ValueError("local snapshot roster is not exact")

    files: list[dict[str, Any]] = []
    for relative, role in EXPECTED_SNAPSHOT_FILES.items():
        link = snapshot_root / relative
        if not link.is_symlink():
            raise ValueError(f"snapshot entry is not a cache symlink: {relative}")
        target = link.resolve(strict=True)
        try:
            target.relative_to(blobs_root)
        except ValueError as error:
            raise ValueError(f"snapshot symlink escapes blobs directory: {relative}") from error
        if not target.is_file() or target.is_symlink():
            raise ValueError(f"resolved cache blob is not a regular file: {relative}")
        before = target.stat()
        digest = sha256_file(target)
        after = target.stat()
        identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if identity_before != identity_after:
            raise ValueError(f"cache blob changed while being hashed: {relative}")
        blob_id = target.name
        is_sha256_blob = len(blob_id) == 64 and all(c in "0123456789abcdef" for c in blob_id)
        if is_sha256_blob and blob_id != digest:
            raise ValueError(f"LFS blob identifier does not match content SHA-256: {relative}")
        files.append(
            {
                "path": relative,
                "role": role,
                "storage": "huggingface_cache_symlink",
                "blob_id": blob_id,
                "blob_id_kind": "lfs_sha256" if is_sha256_blob else "git_object_id",
                "lfs_content_address_match": True if is_sha256_blob else None,
                "size_bytes": after.st_size,
                "sha256": digest,
                "stable_identity_while_hashed": True,
                "symlink_target_beneath_blobs_directory": True,
            }
        )
    files.sort(key=lambda item: item["path"])
    return {
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "repo_type": identity["repo_type"],
        "repo_id": identity["repo_id"],
        "revision": identity["revision"],
        "files": files,
        "exact_file_count": len(files),
        "total_size_bytes": sum(item["size_bytes"] for item in files),
        "roster_sha256": canonical_json_sha256(files),
        "hash_algorithm": "sha256",
        "all_files_stream_hashed": True,
        "all_file_identities_stable": True,
        "all_cache_symlinks_contained": True,
        "all_lfs_content_addresses_matched": True,
        "model_loaded": False,
        "weights_deserialized": False,
        "tokenizer_instantiated": False,
        "inference_executed": False,
        "g4_records_accessed_or_generated": False,
    }


def _package_symlinks(package_dir: Path) -> list[str]:
    found: list[str] = []
    for root, directory_names, file_names in os.walk(package_dir, followlinks=False):
        root_path = Path(root)
        for name in (*directory_names, *file_names):
            path = root_path / name
            if path.is_symlink():
                found.append(path.relative_to(package_dir).as_posix())
    return sorted(found)


def _artifact_hashes(package_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        role: {
            "path": relative,
            "sha256": sha256_file(package_dir / relative),
            "size_bytes": (package_dir / relative).stat().st_size,
        }
        for role, relative in PACKAGE_PATHS.items()
    }


def _build_checks() -> dict[str, Any]:
    return {
        "schema_version": CHECKS_SCHEMA_VERSION,
        "required_check_ids": REQUIRED_CHECK_IDS,
        "checks": [{"check_id": check_id, "status": "pass"} for check_id in REQUIRED_CHECK_IDS],
        "all_required_checks_passed": True,
        "model_loaded": False,
        "weights_deserialized": False,
        "g4_execution_authorized": False,
    }


def _verification_semantics(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Compare verification meaning while retaining each environment's CLI version."""
    return {key: value for key, value in receipt.items() if key != "verifier_version"}


def validate_package(
    *,
    package_dir: Path,
    cache_root: Path,
    contract: Mapping[str, Any],
    contract_path: Path,
    consumer_repo_root: Path,
    verifier: OfficialVerifier = run_huggingface_verifier,
    verifier_executable: str = "hf",
) -> dict[str, Any]:
    package_dir = package_dir.resolve()
    if _package_symlinks(package_dir):
        raise ValueError("attestation package contains symlinks")
    contract_validation = validate_contract(
        contract,
        contract_path=contract_path,
        consumer_repo_root=consumer_repo_root,
    )
    expected_files = set(PACKAGE_PATHS.values()) | {"package_manifest.json"}
    observed_files = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    if observed_files != expected_files:
        raise ValueError("attestation package file set is not exact")
    manifest_path = package_dir / "package_manifest.json"
    manifest = load_json(manifest_path)
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("package_schema_version") != PACKAGE_SCHEMA_VERSION
        or manifest.get("contract_id") != contract["contract_id"]
        or manifest.get("contract_sha256") != contract_validation["contract_sha256"]
        or manifest.get("complete") is not True
        or manifest.get("atomic_publish") is not True
        or manifest.get("manifest_written_last") is not True
        or manifest.get("model_loaded") is not False
        or manifest.get("g4_execution_authorized") is not False
    ):
        raise ValueError("attestation package manifest boundary drifted")
    if manifest.get("artifacts") != _artifact_hashes(package_dir):
        raise ValueError("attestation package artifact binding failed")
    if not all(
        manifest_path.stat().st_mtime_ns >= (package_dir / path).stat().st_mtime_ns
        for path in PACKAGE_PATHS.values()
    ):
        raise ValueError("attestation package manifest was not written last")

    attestation = load_json(package_dir / PACKAGE_PATHS["snapshot_attestation"])
    observed_snapshot = inspect_snapshot(cache_root, contract)
    if canonical_json_sha256(attestation) != canonical_json_sha256(observed_snapshot):
        raise ValueError("live snapshot bytes do not match the package attestation")
    recorded_verification = load_json(package_dir / PACKAGE_PATHS["official_verification"])
    fresh_verification = verifier(cache_root, contract, verifier_executable)
    if canonical_json_sha256(_verification_semantics(recorded_verification)) != canonical_json_sha256(
        _verification_semantics(fresh_verification)
    ):
        raise ValueError("official Hub verification replay mismatch")
    checks = load_json(package_dir / PACKAGE_PATHS["checks"])
    if (
        checks.get("schema_version") != CHECKS_SCHEMA_VERSION
        or checks.get("required_check_ids") != REQUIRED_CHECK_IDS
        or [row.get("check_id") for row in checks.get("checks", [])] != REQUIRED_CHECK_IDS
        or any(row.get("status") != "pass" for row in checks.get("checks", []))
        or checks.get("all_required_checks_passed") is not True
        or checks.get("model_loaded") is not False
        or checks.get("weights_deserialized") is not False
        or checks.get("g4_execution_authorized") is not False
    ):
        raise ValueError("producer attestation checks are incomplete")
    telemetry = load_json(package_dir / PACKAGE_PATHS["telemetry"])
    if (
        telemetry.get("schema_version") != TELEMETRY_SCHEMA_VERSION
        or telemetry.get("model_loaded") is not False
        or telemetry.get("weights_deserialized") is not False
        or telemetry.get("tokenizer_instantiated") is not False
        or telemetry.get("inference_executed") is not False
        or telemetry.get("g4_records_accessed_or_generated") is not False
        or telemetry.get("raw_model_bytes_persisted_in_package") is not False
    ):
        raise ValueError("attestation telemetry boundary drifted")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "package_id": manifest["package_id"],
        "contract_id": contract["contract_id"],
        "contract_sha256": contract_validation["contract_sha256"],
        "exact_file_count": attestation["exact_file_count"],
        "total_size_bytes": attestation["total_size_bytes"],
        "roster_sha256": attestation["roster_sha256"],
        "official_hub_verification_passed": True,
        "all_snapshot_bytes_independently_rehashed": True,
        "model_loaded": False,
        "weights_deserialized": False,
        "g4_execution_authorized": False,
        "claim_boundary": "E1 byte identity and provenance only; no model behavior, neural shortcut, reducibility, resonance, transfer, scaling, or allometry evidence",
    }


def build_attestation_package(
    *,
    repo_root: Path,
    consumer_repo_root: Path,
    contract_path: Path,
    cache_root: Path,
    output_dir: Path,
    verifier: OfficialVerifier = run_huggingface_verifier,
    verifier_executable: str = "hf",
) -> Path:
    repo_root = repo_root.resolve()
    consumer_repo_root = consumer_repo_root.resolve()
    contract_path = contract_path.resolve()
    cache_root = cache_root.resolve()
    output_dir = output_dir.resolve()
    assert_path_outside_repo(output_dir, repo_root)
    assert_path_outside_repo(output_dir, consumer_repo_root)
    if output_dir.exists():
        raise FileExistsError(f"refuse to overwrite output directory: {output_dir}")
    contract = load_json(contract_path)
    contract_validation = validate_contract(
        contract,
        contract_path=contract_path,
        consumer_repo_root=consumer_repo_root,
    )
    package_id = f"model-snapshot-attestation-{uuid.uuid4()}"
    staging = output_dir.parent / f".{output_dir.name}.{package_id}.staging"
    if staging.exists():
        raise FileExistsError(f"staging path already exists: {staging}")
    staging.mkdir(parents=True)
    started_at = utc_now()
    phase_seconds: dict[str, float] = {}
    try:
        started = time.perf_counter()
        official = verifier(cache_root, contract, verifier_executable)
        phase_seconds["official_hub_verification"] = max(time.perf_counter() - started, 1e-9)
        started = time.perf_counter()
        attestation = inspect_snapshot(cache_root, contract)
        phase_seconds["streaming_byte_attestation"] = max(time.perf_counter() - started, 1e-9)
        checks = _build_checks()
        write_json(staging / PACKAGE_PATHS["snapshot_attestation"], attestation)
        write_json(staging / PACKAGE_PATHS["official_verification"], official)
        write_json(staging / PACKAGE_PATHS["checks"], checks)
        write_json(
            staging / PACKAGE_PATHS["telemetry"],
            {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "started_at": started_at,
                "completed_at": utc_now(),
                "phase_seconds": phase_seconds,
                "resources": {
                    "python": platform.python_version(),
                    "device": "cpu_streaming_file_io",
                    "hash_chunk_bytes": 1048576,
                },
                "bytes_read_for_hashing": attestation["total_size_bytes"],
                "model_loaded": False,
                "weights_deserialized": False,
                "tokenizer_instantiated": False,
                "inference_executed": False,
                "g4_records_accessed_or_generated": False,
                "raw_model_bytes_persisted_in_package": False,
                "cache_path_persisted": False,
                "wall_time_io_and_storage_not_combined_with_flops": True,
                "claim_classification": "operational_attestation_telemetry_not_scientific_evidence",
            },
        )
        producer_source = repo_root / contract["implementation_contract"]["producer_path"]
        consumer_source = consumer_repo_root / contract["implementation_contract"]["consumer_path"]
        if not producer_source.is_file() or not consumer_source.is_file():
            raise ValueError("attestation implementation source is incomplete")
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "package_schema_version": PACKAGE_SCHEMA_VERSION,
            "package_id": package_id,
            "contract_id": contract["contract_id"],
            "contract_sha256": contract_validation["contract_sha256"],
            "created_at": started_at,
            "completed_at": utc_now(),
            "artifacts": _artifact_hashes(staging),
            "implementation_source_sha256": {
                "producer": sha256_file(producer_source),
                "consumer": sha256_file(consumer_source),
            },
            "complete": True,
            "atomic_publish": True,
            "manifest_written_last": True,
            "model_loaded": False,
            "weights_deserialized": False,
            "g4_execution_authorized": False,
            "claim_classification": contract["claim_classification"],
            "claims_not_supported": contract["claims_not_supported"],
        }
        write_json(staging / "package_manifest.json", manifest)
        validation = validate_package(
            package_dir=staging,
            cache_root=cache_root,
            contract=contract,
            contract_path=contract_path,
            consumer_repo_root=consumer_repo_root,
            verifier=lambda _cache, _contract, _executable: official,
            verifier_executable=verifier_executable,
        )
        if not validation["valid"]:
            raise RuntimeError("producer self-validation failed")
        os.replace(staging, output_dir)
        print(json.dumps({"package_dir": str(output_dir), "validation": validation}, indent=2, sort_keys=True))
        return output_dir
    except Exception as error:
        failure_path = output_dir.parent / f"{output_dir.name}.{package_id}.failure.json"
        try:
            write_json_atomic_new(
                failure_path,
                {
                    "schema_version": "sno.system_resonance_model_snapshot_attestation_failure.v0.1",
                    "contract_id": contract.get("contract_id"),
                    "contract_sha256": contract_validation.get("contract_sha256"),
                    "package_id": package_id,
                    "failed_at": utc_now(),
                    "error_type": error.__class__.__name__,
                    "error_message": str(error),
                    "atomic_package_published": False,
                    "staging_cleaned_after_receipt": True,
                    "model_loaded": False,
                    "weights_deserialized": False,
                    "g4_execution_authorized": False,
                    "raw_model_bytes_in_receipt": False,
                    "claim_classification": "attestation_failure_not_scientific_falsifier",
                },
            )
        except OSError:
            pass
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a read-only model snapshot byte-attestation package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--consumer-repo-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verifier-executable", default="hf")
    return parser


def validate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a model snapshot attestation package from its producer.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--consumer-repo-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--verifier-executable", default="hf")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    build_attestation_package(
        repo_root=args.repo_root,
        consumer_repo_root=args.consumer_repo_root,
        contract_path=args.contract,
        cache_root=args.cache_root,
        output_dir=args.output_dir,
        verifier_executable=args.verifier_executable,
    )


def validate_main(argv: Sequence[str] | None = None) -> None:
    args = validate_parser().parse_args(argv)
    contract_path = args.contract.resolve()
    result = validate_package(
        package_dir=args.package_dir,
        cache_root=args.cache_root,
        contract=load_json(contract_path),
        contract_path=contract_path,
        consumer_repo_root=args.consumer_repo_root.resolve(),
        verifier_executable=args.verifier_executable,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
