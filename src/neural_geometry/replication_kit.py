"""M2-R1/M2-E3 external replication kit builder and fail-closed validator.

The kit is self-contained authoring input for an independent external author:
it binds exact source bytes, expected reference values, commands, independence
rules, stop conditions, and a deprecation policy for one frozen claim. Kits are
written outside Git, contain no model access or raw payloads, and never
self-attest E3/E4 evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Callable, Mapping

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
)
from neural_geometry.cli_validation import emit_validation_result


KIT_SPEC_SCHEMA_VERSION = "sno.replication_kit_spec.v1"
KIT_SCHEMA_VERSION = "sno.replication_kit.v1"
KIT_VALIDATION_SCHEMA_VERSION = "sno.replication_kit_validation.v1"
KIT_BUILD_REPORT_SCHEMA_VERSION = "sno.replication_kit_build_report.v1"
KIT_EVIDENCE_CLASS = "EXTERNAL_REPLICATION_AUTHORING_INPUTS"
KIT_CLAIM_CLASSIFICATION = "replication_kit_not_scientific_evidence"
SELF_BUILT_EVIDENCE_STAGES = ("E0", "E1", "E2")
REQUIRED_BOUNDARY = {
    "execution_authorized": False,
    "local_self_attestation_accepted": False,
    "external_author_required": True,
    "required_disposition": "abstain",
    "replication_complete": False,
    "contains_claim_bearing_result": False,
}
DEPRECATION_POLICY_FIELDS = ("versioning", "immutability", "supersession")

KIT_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")
KIT_VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

ALLOWED_COMMAND_PATTERNS = (
    re.compile(r"^uv run pytest [A-Za-z0-9_./ -]+$"),
    re.compile(r"^uv run ng-validate-[a-z0-9-]+( --[a-z0-9-]+( [A-Za-z0-9_./:-]+)?)*$"),
    re.compile(r"^uv run python scripts/validate_stage.py [a-z0-9-]+$"),
)
PROHIBITED_COMMAND_TOKENS = (
    "--authorize",
    "--execute",
    "--lab-root",
    "--output",
    "ng-run-",
    ";",
    "&&",
    "||",
    "|",
    ">",
    "<",
    "`",
    "$(",
    "..",
    "/Users/",
    "/home/",
)
PROHIBITED_MARKERS = (
    "prompt_text",
    ".safetensors",
    "raw_hidden_states",
    "raw_logits",
    "model_weights",
    "validated sno",
    "production ready",
    "steering safe",
    "/Users/",
    "/home/",
    "C:\\Users\\",
)
MANIFEST_FILENAME = "manifest.json"
README_FILENAME = "README.md"
README_ROLE = "author_instructions"
REFERENCE_FIXTURE_ROLE = "reference_fixture"
REQUIRED_CLAIM_FIELDS = ("claim_id", "claim_statement", "claim_boundary")


def _is_nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except (OverflowError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _path_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def _exact_scalar_equal(left: object, right: object) -> bool:
    return type(left) is type(right) and left == right


def _boundary_matches(boundary: object) -> bool:
    if not isinstance(boundary, Mapping):
        return False
    if set(boundary) != set(REQUIRED_BOUNDARY):
        return False
    return all(
        _exact_scalar_equal(boundary.get(key), expected)
        for key, expected in REQUIRED_BOUNDARY.items()
    )


def _is_valid_relative_source_path(raw_path: str) -> bool:
    if not raw_path or raw_path != raw_path.strip():
        return False
    if any(ord(character) < 32 for character in raw_path):
        return False
    if raw_path.startswith("~") or "\\" in raw_path:
        return False
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return False
    parts = candidate.parts
    if not parts:
        return False
    return all(part not in {"", ".", ".."} for part in parts)


def _is_valid_kit_path(raw_path: str) -> bool:
    return _is_valid_relative_source_path(raw_path)


def _command_problems(command: str) -> list[str]:
    problems: list[str] = []
    if any(token in command for token in PROHIBITED_COMMAND_TOKENS):
        problems.append("prohibited_token")
    elif not any(pattern.fullmatch(command) for pattern in ALLOWED_COMMAND_PATTERNS):
        problems.append("not_allowlisted")
    return problems


def _valid_expected_exit_code(value: object) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value in (0, 1)
    )


def validate_replication_kit_spec(
    spec: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate a replication kit specification without building the kit."""
    errors: list[str] = []
    if not isinstance(spec, Mapping):
        return {
            "schema_version": KIT_SPEC_SCHEMA_VERSION,
            "valid": False,
            "errors": ["invalid_schema_version"],
            "kit_id": None,
        }

    kit_id = spec.get("kit_id")
    if spec.get("schema_version") != KIT_SPEC_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if not isinstance(kit_id, str) or not KIT_ID_PATTERN.fullmatch(kit_id):
        errors.append("invalid_kit_id")
    kit_version = spec.get("kit_version")
    if not isinstance(kit_version, str) or not KIT_VERSION_PATTERN.fullmatch(kit_version):
        errors.append("invalid_kit_version")

    claim = spec.get("claim")
    if not isinstance(claim, Mapping):
        errors.append("invalid_claim")
        claim = {}
    else:
        for field in REQUIRED_CLAIM_FIELDS:
            if not _is_nonempty_string(claim.get(field)):
                errors.append("invalid_claim")
        evidence_stage = claim.get("evidence_stage")
        if not _is_nonempty_string(evidence_stage):
            errors.append("invalid_claim")
        elif evidence_stage not in SELF_BUILT_EVIDENCE_STAGES:
            errors.append("evidence_stage_not_eligible")
        if claim.get("external_replication_claimed") is not False:
            errors.append("external_replication_claimed_must_be_false")
        if claim.get("is_scientific_evidence") is not False:
            errors.append("scientific_evidence_must_be_false")

    source_files = spec.get("source_files")
    if not isinstance(source_files, list) or not source_files:
        errors.append("invalid_source_files")
    else:
        seen_paths: set[str] = set()
        for entry in source_files:
            if not isinstance(entry, Mapping):
                errors.append("invalid_source_files")
                continue
            path = entry.get("path")
            role = entry.get("role")
            if not isinstance(path, str) or not _is_valid_relative_source_path(path):
                errors.append("invalid_source_files")
                continue
            if not _is_nonempty_string(role) or path in seen_paths:
                errors.append("invalid_source_files")
                continue
            seen_paths.add(path)
            if repo_root is not None:
                root = Path(repo_root).resolve()
                resolved = (root / path).resolve()
                if resolved != root and root not in resolved.parents:
                    errors.append("invalid_source_files")
                    continue
                if not resolved.is_file():
                    errors.append(f"source_file_not_found:{path}")

    commands = spec.get("commands")
    if not isinstance(commands, list) or not commands:
        errors.append("invalid_commands")
    else:
        seen_command_ids: set[str] = set()
        for entry in commands:
            if not isinstance(entry, Mapping):
                errors.append("invalid_commands")
                continue
            command_id = entry.get("command_id")
            command = entry.get("command")
            outcome = entry.get("expected_qualitative_outcome")
            if (
                not _is_nonempty_string(command_id)
                or not _is_nonempty_string(command)
                or not _is_nonempty_string(outcome)
                or command_id in seen_command_ids
            ):
                errors.append("invalid_commands")
                if not _is_nonempty_string(command_id):
                    continue
            seen_command_ids.add(str(command_id))
            if not _valid_expected_exit_code(entry.get("expected_exit_code")):
                errors.append(f"invalid_expected_exit_code:{command_id}")
            if _is_nonempty_string(command):
                problems = _command_problems(str(command))
                if "prohibited_token" in problems:
                    errors.append(f"command_contains_prohibited_token:{command_id}")
                elif "not_allowlisted" in problems:
                    errors.append(f"command_not_allowlisted:{command_id}")

    independence_rules = spec.get("independence_rules")
    if (
        not isinstance(independence_rules, list)
        or not independence_rules
        or any(not _is_nonempty_string(item) for item in independence_rules)
    ):
        errors.append("missing_independence_rules")

    stop_conditions = spec.get("stop_conditions")
    if (
        not isinstance(stop_conditions, list)
        or not stop_conditions
        or any(not _is_nonempty_string(item) for item in stop_conditions)
    ):
        errors.append("missing_stop_conditions")

    deprecation_policy = spec.get("deprecation_policy")
    if not isinstance(deprecation_policy, Mapping) or any(
        not _is_nonempty_string(deprecation_policy.get(field))
        for field in DEPRECATION_POLICY_FIELDS
    ):
        errors.append("invalid_deprecation_policy")

    return {
        "schema_version": KIT_SPEC_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "kit_id": kit_id if isinstance(kit_id, str) else None,
    }


def _extract_reference_values(fixture_bytes: bytes) -> dict[str, float]:
    try:
        payload = json.loads(fixture_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("reference fixture must be a UTF-8 JSON object") from exc
    if not isinstance(payload, dict):
        raise ValueError("reference fixture must be a JSON object")
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("reference fixture must declare a non-empty metrics object")
    values: dict[str, float] = {}
    for name, metric in metrics.items():
        if not isinstance(metric, dict):
            raise ValueError(f"reference fixture metric must be an object: {name}")
        numeric = _finite_number(metric.get("value"))
        if numeric is None:
            raise ValueError(f"reference fixture metric value must be numeric: {name}")
        values[str(name)] = numeric
    return values


def _run_git(repo_root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )


def _git_head(repo_root: Path) -> str:
    completed = _run_git(repo_root, "rev-parse", "HEAD")
    if completed.returncode != 0:
        raise RuntimeError("repository HEAD could not be resolved")
    commit = completed.stdout.strip()
    if not COMMIT_PATTERN.fullmatch(commit):
        raise RuntimeError("repository HEAD must be a full 40-character lowercase commit")
    return commit


def _git_tracked_paths(repo_root: Path) -> set[str]:
    completed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("repository tracked-file inventory could not be read")
    return {item.decode("utf-8") for item in completed.stdout.split(b"\0") if item}


def _git_head_file_bytes(repo_root: Path, relative_path: str) -> bytes | None:
    completed = subprocess.run(
        ["git", "show", f"HEAD:{relative_path}"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout


def _source_file_binding_error(
    repo_root: Path,
    relative_path: str,
    tracked_paths: set[str],
) -> str | None:
    if relative_path not in tracked_paths:
        return f"source_file_not_tracked:{relative_path}"
    head_bytes = _git_head_file_bytes(repo_root, relative_path)
    working_path = repo_root / relative_path
    if head_bytes is None or not working_path.is_file():
        return f"source_file_dirty:{relative_path}"
    if working_path.read_bytes() != head_bytes:
        return f"source_file_dirty:{relative_path}"
    return None


def _render_readme(
    *,
    spec: Mapping[str, Any],
    producer_commit: str,
    source_files: list[dict[str, Any]],
    expected_reference_values: Mapping[str, float],
    expected_reference_values_source: str,
) -> str:
    claim = spec["claim"]
    lines: list[str] = [
        f"# Replication Kit: {spec['kit_id']}",
        "",
        (
            "This kit contains authoring inputs only. It is not scientific evidence, "
            "does not claim E3 or E4 evidence, and requires an independent external "
            "author plus an independence review. The required disposition remains "
            "`abstain` until external evidence exists."
        ),
        "",
        "## Bindings",
        "",
        f"- Kit ID: `{spec['kit_id']}`",
        f"- Kit version: `{spec['kit_version']}`",
        f"- Kit schema: `{KIT_SCHEMA_VERSION}`",
        f"- Evidence class: `{KIT_EVIDENCE_CLASS}`",
        f"- Claim classification: `{KIT_CLAIM_CLASSIFICATION}`",
        "- Producer repository: `neural-geometry`",
        f"- Producer commit: `{producer_commit}`",
        f"- Verifier baseline: `neural-geometry` at `{producer_commit}` (`docs/validation.md`)",
        "- Required disposition: `abstain`",
        "",
        "## Claim",
        "",
        f"- Claim ID: `{claim['claim_id']}`",
        f"- Evidence stage: `{claim['evidence_stage']}`",
        f"- Claim statement: {claim['claim_statement']}",
        f"- Claim boundary: {claim['claim_boundary']}",
        f"- External replication claimed: `{str(claim['external_replication_claimed']).lower()}`",
        f"- Scientific evidence: `{str(claim['is_scientific_evidence']).lower()}`",
        "",
        "## Boundary",
        "",
        "- `execution_authorized`: `false`",
        "- `local_self_attestation_accepted`: `false`",
        "- `external_author_required`: `true`",
        "- `required_disposition`: `abstain`",
        "- `replication_complete`: `false`",
        "- `contains_claim_bearing_result`: `false`",
        "",
        "## Files",
        "",
        "| Kit path | Role | SHA-256 | Size (bytes) |",
        "| --- | --- | --- | --- |",
    ]
    for entry in source_files:
        lines.append(
            f"| `files/{entry['path']}` | `{entry['role']}` | "
            f"`{entry['sha256']}` | {entry['size_bytes']} |"
        )
    lines.extend(
        [
            "",
            "## Expected reference values",
            "",
            f"Source: `{expected_reference_values_source}`",
            "",
        ]
    )
    for name in sorted(expected_reference_values):
        lines.append(f"- `{name}`: `{expected_reference_values[name]}`")
    lines.extend(["", "## Commands", ""])
    for command in spec["commands"]:
        lines.extend(
            [
                f"### `{command['command_id']}`",
                "",
                "```bash",
                command["command"],
                "```",
                "",
                f"- Expected exit code: `{command['expected_exit_code']}`",
                f"- Expected qualitative outcome: {command['expected_qualitative_outcome']}",
                "",
            ]
        )
    lines.extend(["## Independence rules", ""])
    for rule in spec["independence_rules"]:
        lines.append(f"- {rule}")
    lines.extend(["", "## Stop conditions", ""])
    for condition in spec["stop_conditions"]:
        lines.append(f"- {condition}")
    lines.extend(["", "## Deprecation policy", ""])
    for field in DEPRECATION_POLICY_FIELDS:
        lines.append(f"- **{field}**: {spec['deprecation_policy'][field]}")
    lines.append("")
    return "\n".join(lines)


def build_replication_kit(
    *,
    spec: Mapping[str, Any],
    repo_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build a deterministic, digest-bound replication kit outside Git."""
    root = Path(repo_root).resolve()
    output = Path(output_dir)
    assert_path_outside_repo(output, root)
    if output.exists():
        raise RuntimeError("replication kit output directory must be absent")

    spec_validation = validate_replication_kit_spec(spec, repo_root=root)
    if not spec_validation["valid"]:
        raise ValueError(
            "invalid replication kit spec: " + ", ".join(spec_validation["errors"])
        )

    tracked_paths = _git_tracked_paths(root)
    for entry in spec["source_files"]:
        binding_error = _source_file_binding_error(root, entry["path"], tracked_paths)
        if binding_error is not None:
            raise ValueError(binding_error)

    producer_commit = _git_head(root)

    source_files: list[dict[str, Any]] = []
    source_bytes: dict[str, bytes] = {}
    for entry in spec["source_files"]:
        relative_path = entry["path"]
        payload = (root / relative_path).read_bytes()
        source_bytes[relative_path] = payload
        source_files.append(
            {
                "path": relative_path,
                "role": entry["role"],
                "sha256": _sha256_bytes(payload),
                "size_bytes": len(payload),
            }
        )
    source_files.sort(key=lambda item: item["path"])

    reference_entries = [
        entry for entry in spec["source_files"] if entry["role"] == REFERENCE_FIXTURE_ROLE
    ]
    if len(reference_entries) != 1:
        raise ValueError(
            "replication kit spec must declare exactly one reference_fixture source file"
        )
    reference_path = reference_entries[0]["path"]
    expected_reference_values = _extract_reference_values(source_bytes[reference_path])
    expected_reference_values_source = f"files/{reference_path}#metrics[*].value"

    readme_text = _render_readme(
        spec=spec,
        producer_commit=producer_commit,
        source_files=source_files,
        expected_reference_values=expected_reference_values,
        expected_reference_values_source=expected_reference_values_source,
    )
    readme_bytes = readme_text.encode("utf-8")

    files: list[dict[str, Any]] = [
        {
            "path": README_FILENAME,
            "role": README_ROLE,
            "sha256": _sha256_bytes(readme_bytes),
            "size_bytes": len(readme_bytes),
        }
    ]
    for entry in source_files:
        files.append(
            {
                "path": f"files/{entry['path']}",
                "role": entry["role"],
                "sha256": entry["sha256"],
                "size_bytes": entry["size_bytes"],
            }
        )
    files.sort(key=lambda item: item["path"])

    manifest: dict[str, Any] = {
        "schema_version": KIT_SCHEMA_VERSION,
        "evidence_class": KIT_EVIDENCE_CLASS,
        "claim_classification": KIT_CLAIM_CLASSIFICATION,
        "kit_id": spec["kit_id"],
        "kit_version": spec["kit_version"],
        "claim": json.loads(json.dumps(spec["claim"])),
        "producer": {
            "repository": "neural-geometry",
            "producer_commit": producer_commit,
        },
        "verifier_baseline": {
            "repository": "neural-geometry",
            "commit": producer_commit,
            "canonical_command_contract": "docs/validation.md",
        },
        "files": files,
        "expected_reference_values": expected_reference_values,
        "expected_reference_values_source": expected_reference_values_source,
        "commands": json.loads(json.dumps(spec["commands"])),
        "independence_rules": list(spec["independence_rules"]),
        "stop_conditions": list(spec["stop_conditions"]),
        "deprecation_policy": json.loads(json.dumps(spec["deprecation_policy"])),
        "boundary": dict(REQUIRED_BOUNDARY),
    }
    manifest["manifest_sha256"] = canonical_json_sha256(manifest)

    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise RuntimeError("replication kit output directory must be absent") from exc

    (output / README_FILENAME).write_bytes(readme_bytes)
    for relative_path in sorted(source_bytes):
        destination = output / "files" / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source_bytes[relative_path])
    (output / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _manifest_command_errors(commands: list[Any]) -> list[str]:
    errors: list[str] = []
    seen_command_ids: set[str] = set()
    for index, entry in enumerate(commands):
        if not isinstance(entry, Mapping):
            errors.append(f"invalid_command:index_{index}")
            continue
        command_id = entry.get("command_id")
        if not _is_nonempty_string(command_id):
            errors.append(f"invalid_command:index_{index}")
            continue
        command_id_text = str(command_id)
        if command_id_text in seen_command_ids:
            errors.append(f"invalid_command:{command_id_text}")
        seen_command_ids.add(command_id_text)
        command = entry.get("command")
        outcome = entry.get("expected_qualitative_outcome")
        if not _is_nonempty_string(command) or not _is_nonempty_string(outcome):
            errors.append(f"invalid_command:{command_id_text}")
            continue
        if not _valid_expected_exit_code(entry.get("expected_exit_code")):
            errors.append(f"invalid_expected_exit_code:{command_id_text}")
        problems = _command_problems(str(command))
        if "prohibited_token" in problems:
            errors.append(f"command_contains_prohibited_token:{command_id_text}")
        elif "not_allowlisted" in problems:
            errors.append(f"command_not_allowlisted:{command_id_text}")
    return errors


def _scan_prohibited_markers(text: str) -> list[str]:
    lowered = text.lower()
    return [
        f"prohibited_marker:{marker}"
        for marker in PROHIBITED_MARKERS
        if marker.lower() in lowered
    ]


def validate_replication_kit(
    kit_dir: Path,
    *,
    repo_root: Path | None = None,
    run_commands: bool = False,
    command_runner: Callable[[list[str], Path], subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of a built replication kit; never raises on kit content."""
    errors: list[str] = []
    kit_path = Path(kit_dir)
    manifest_path = kit_path / MANIFEST_FILENAME
    declared_files: list[dict[str, Any]] = []
    command_count = 0
    kit_id: str | None = None
    evidence_stage: str | None = None
    external_replication_claimed: Any = None
    required_disposition: Any = None
    claim_classification: Any = None
    commands_executed = False
    command_results: list[dict[str, Any]] = []

    def result() -> dict[str, Any]:
        return {
            "schema_version": KIT_VALIDATION_SCHEMA_VERSION,
            "valid": not errors,
            "errors": sorted(set(errors)),
            "kit_id": kit_id,
            "file_count": len(declared_files),
            "command_count": command_count,
            "evidence_stage": evidence_stage,
            "external_replication_claimed": external_replication_claimed,
            "required_disposition": required_disposition,
            "claim_classification": claim_classification,
            "commands_executed": commands_executed,
            "command_results": command_results,
        }

    if not manifest_path.is_file():
        errors.append("missing_manifest")
        return result()
    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
        manifest = json.loads(manifest_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        errors.append("invalid_manifest_json")
        return result()
    if not isinstance(manifest, dict):
        errors.append("invalid_manifest_json")
        return result()

    if manifest.get("schema_version") != KIT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if manifest.get("evidence_class") != KIT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if manifest.get("claim_classification") != KIT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    else:
        claim_classification = KIT_CLAIM_CLASSIFICATION

    raw_kit_id = manifest.get("kit_id")
    if not isinstance(raw_kit_id, str) or not KIT_ID_PATTERN.fullmatch(raw_kit_id):
        errors.append("invalid_kit_id")
    else:
        kit_id = raw_kit_id
    raw_kit_version = manifest.get("kit_version")
    if not isinstance(raw_kit_version, str) or not KIT_VERSION_PATTERN.fullmatch(raw_kit_version):
        errors.append("invalid_kit_version")

    claim = manifest.get("claim")
    if not isinstance(claim, Mapping):
        errors.append("invalid_claim")
        claim = {}
    else:
        for field in REQUIRED_CLAIM_FIELDS:
            if not _is_nonempty_string(claim.get(field)):
                errors.append("invalid_claim")
        raw_stage = claim.get("evidence_stage")
        if not _is_nonempty_string(raw_stage):
            errors.append("invalid_claim")
        else:
            evidence_stage = str(raw_stage)
            if raw_stage not in SELF_BUILT_EVIDENCE_STAGES:
                errors.append("evidence_stage_not_eligible")
        external_replication_claimed = claim.get("external_replication_claimed")
        if external_replication_claimed is not False:
            errors.append("external_replication_claimed_must_be_false")
        if claim.get("is_scientific_evidence") is not False:
            errors.append("scientific_evidence_must_be_false")

    boundary = manifest.get("boundary")
    if isinstance(boundary, Mapping):
        raw_disposition = boundary.get("required_disposition")
        if isinstance(raw_disposition, str):
            required_disposition = raw_disposition
    if not _boundary_matches(boundary):
        errors.append("invalid_boundary")

    producer = manifest.get("producer")
    producer_commit: str | None = None
    if not isinstance(producer, Mapping) or producer.get("repository") != "neural-geometry":
        errors.append("invalid_producer_commit")
    else:
        raw_commit = producer.get("producer_commit")
        if not isinstance(raw_commit, str) or not COMMIT_PATTERN.fullmatch(raw_commit):
            errors.append("invalid_producer_commit")
        else:
            producer_commit = raw_commit

    verifier_baseline = manifest.get("verifier_baseline")
    if (
        not isinstance(verifier_baseline, Mapping)
        or verifier_baseline.get("repository") != "neural-geometry"
        or verifier_baseline.get("canonical_command_contract") != "docs/validation.md"
        or not isinstance(verifier_baseline.get("commit"), str)
        or not COMMIT_PATTERN.fullmatch(str(verifier_baseline.get("commit")))
    ):
        errors.append("invalid_verifier_baseline")

    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        errors.append("missing_files")
        raw_files = []
    declared_paths: set[str] = set()
    declared_order: list[str] = []
    for index, entry in enumerate(raw_files):
        if not isinstance(entry, Mapping):
            errors.append(f"invalid_file_path:<index_{index}>")
            continue
        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not _is_valid_kit_path(raw_path):
            label = raw_path if isinstance(raw_path, str) and raw_path else f"<index_{index}>"
            errors.append(f"invalid_file_path:{label}")
            continue
        if raw_path in declared_paths:
            errors.append(f"invalid_file_path:{raw_path}")
            continue
        if raw_path != README_FILENAME and not raw_path.startswith("files/"):
            errors.append(f"invalid_file_path:{raw_path}")
            continue
        declared_paths.add(raw_path)
        declared_order.append(raw_path)
        role = entry.get("role")
        sha256 = entry.get("sha256")
        size_bytes = entry.get("size_bytes")
        if (
            not _is_nonempty_string(role)
            or not isinstance(sha256, str)
            or not SHA256_PATTERN.fullmatch(sha256)
            or not isinstance(size_bytes, int)
            or isinstance(size_bytes, bool)
            or size_bytes < 0
        ):
            errors.append(f"invalid_file_path:{raw_path}")
            continue
        declared_files.append(dict(entry))
        actual_path = kit_path / raw_path
        if not _path_is_file(actual_path):
            errors.append(f"file_missing:{raw_path}")
            continue
        try:
            content = actual_path.read_bytes()
        except OSError:
            errors.append(f"file_missing:{raw_path}")
            continue
        if len(content) != size_bytes:
            errors.append(f"file_size_mismatch:{raw_path}")
        if _sha256_bytes(content) != sha256:
            errors.append(f"file_sha256_mismatch:{raw_path}")

    if declared_order != sorted(declared_order):
        errors.append("file_list_not_sorted")
    readme_entries = [
        entry for entry in declared_files if entry.get("path") == README_FILENAME
    ]
    if len(readme_entries) != 1 or readme_entries[0].get("role") != README_ROLE:
        errors.append("missing_author_instructions")

    actual_paths: set[str] = set()
    if kit_path.is_dir():
        for item in sorted(kit_path.rglob("*")):
            if not item.is_file():
                continue
            relative = item.relative_to(kit_path).as_posix()
            if relative == MANIFEST_FILENAME:
                continue
            actual_paths.add(relative)
    for relative in sorted(actual_paths - declared_paths):
        errors.append(f"undeclared_kit_file:{relative}")

    raw_manifest_sha256 = manifest.get("manifest_sha256")
    unsealed = {
        key: value for key, value in manifest.items() if key != "manifest_sha256"
    }
    if not isinstance(raw_manifest_sha256, str) or not SHA256_PATTERN.fullmatch(
        raw_manifest_sha256
    ):
        errors.append("invalid_manifest_sha256")
    elif raw_manifest_sha256 != canonical_json_sha256(unsealed):
        errors.append("manifest_sha256_mismatch")

    commands = manifest.get("commands")
    if not isinstance(commands, list) or not commands:
        errors.append("missing_commands")
        commands = []
        command_count = 0
    else:
        command_count = len(commands)
        errors.extend(_manifest_command_errors(commands))

    expected_values = manifest.get("expected_reference_values")
    parsed_expected_values: dict[str, float] | None = None
    if not isinstance(expected_values, Mapping) or not expected_values:
        errors.append("invalid_expected_reference_values")
    else:
        parsed_expected_values = {}
        for name, value in expected_values.items():
            numeric = _finite_number(value)
            if not isinstance(name, str) or not name or numeric is None:
                errors.append("invalid_expected_reference_values")
                parsed_expected_values = None
                break
            parsed_expected_values[name] = numeric

    reference_entries = [
        entry
        for entry in declared_files
        if entry.get("role") == REFERENCE_FIXTURE_ROLE
    ]
    if len(reference_entries) != 1:
        errors.append("invalid_expected_reference_values")
    else:
        reference_path = str(reference_entries[0]["path"])
        expected_source = f"{reference_path}#metrics[*].value"
        if manifest.get("expected_reference_values_source") != expected_source:
            errors.append("invalid_expected_reference_values")
        reference_file = kit_path / reference_path
        if _path_is_file(reference_file):
            try:
                derived_values = _extract_reference_values(reference_file.read_bytes())
            except (OSError, ValueError):
                errors.append("invalid_expected_reference_values")
            else:
                if (
                    parsed_expected_values is None
                    or set(derived_values) != set(parsed_expected_values)
                    or any(
                        derived_values[name] != parsed_expected_values[name]
                        for name in derived_values
                    )
                ):
                    errors.append("invalid_expected_reference_values")

    deprecation_policy = manifest.get("deprecation_policy")
    if not isinstance(deprecation_policy, Mapping) or any(
        not _is_nonempty_string(deprecation_policy.get(field))
        for field in DEPRECATION_POLICY_FIELDS
    ):
        errors.append("invalid_deprecation_policy")

    for field, error_code in (
        ("independence_rules", "missing_independence_rules"),
        ("stop_conditions", "missing_stop_conditions"),
    ):
        value = manifest.get(field)
        if (
            not isinstance(value, list)
            or not value
            or any(not _is_nonempty_string(item) for item in value)
        ):
            errors.append(error_code)

    scan_texts: list[str] = [manifest_text]
    if kit_path.is_dir():
        for item in sorted(kit_path.rglob("*")):
            if not item.is_file():
                continue
            if item.parent == kit_path and item.name == MANIFEST_FILENAME:
                continue
            try:
                scan_texts.append(item.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError):
                continue
    for text in scan_texts:
        errors.extend(_scan_prohibited_markers(text))

    if run_commands:
        if errors:
            errors.append("commands_not_executed_kit_invalid")
        elif repo_root is None:
            errors.append("repo_root_required_for_command_execution")
        else:
            root = Path(repo_root).resolve()
            try:
                head = _git_head(root)
            except (OSError, RuntimeError):
                head = None
            if producer_commit is None or head != producer_commit:
                errors.append("repo_head_does_not_match_producer_commit")
            else:
                for entry in commands:
                    if not isinstance(entry, Mapping):
                        continue
                    command_id = entry.get("command_id")
                    command = entry.get("command")
                    expected_exit_code = entry.get("expected_exit_code")
                    if (
                        not _is_nonempty_string(command_id)
                        or not _is_nonempty_string(command)
                        or not _valid_expected_exit_code(expected_exit_code)
                    ):
                        continue
                    if _command_problems(str(command)):
                        continue
                    try:
                        argv = shlex.split(str(command))
                    except ValueError:
                        errors.append(f"invalid_command:{command_id}")
                        continue
                    if not argv:
                        errors.append(f"invalid_command:{command_id}")
                        continue
                    if command_runner is not None:
                        completed = command_runner(argv, root)
                    else:
                        completed = subprocess.run(
                            argv,
                            cwd=root,
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                    matched = completed.returncode == expected_exit_code
                    command_results.append(
                        {
                            "command_id": command_id,
                            "argv": list(argv),
                            "returncode": completed.returncode,
                            "expected_exit_code": expected_exit_code,
                            "matched": matched,
                        }
                    )
                    if not matched:
                        errors.append(f"command_exit_code_mismatch:{command_id}")
                commands_executed = bool(command_results)

    return result()


def _build_report(
    *,
    built: bool,
    valid: bool,
    errors: list[str],
    kit_dir: Path,
    manifest_sha256: str | None = None,
    file_count: int = 0,
    command_count: int = 0,
    evidence_stage: str | None = None,
    boundary: dict[str, Any] | None = None,
    validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": KIT_BUILD_REPORT_SCHEMA_VERSION,
        "built": built,
        "valid": valid,
        "kit_dir": str(kit_dir),
        "manifest_sha256": manifest_sha256,
        "file_count": file_count,
        "command_count": command_count,
        "evidence_stage": evidence_stage,
        "boundary": boundary,
        "errors": sorted(set(errors)),
    }
    if validation is not None:
        report["validation"] = validation
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build an external replication kit outside Git."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    spec_path = args.spec if args.spec.is_absolute() else repo_root / args.spec
    output_dir = args.output
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise ValueError("replication kit spec must be a JSON object")
        manifest = build_replication_kit(
            spec=spec,
            repo_root=repo_root,
            output_dir=output_dir,
        )
    except Exception as exc:  # noqa: BLE001 - the CLI must report every failure structurally
        report = _build_report(
            built=False,
            valid=False,
            errors=[str(exc)],
            kit_dir=output_dir,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 1

    validation = validate_replication_kit(
        output_dir,
        repo_root=repo_root,
        run_commands=False,
    )
    report = _build_report(
        built=True,
        valid=bool(validation["valid"]),
        errors=list(validation["errors"]),
        kit_dir=output_dir,
        manifest_sha256=manifest["manifest_sha256"],
        file_count=len(manifest["files"]),
        command_count=len(manifest["commands"]),
        evidence_stage=manifest["claim"]["evidence_stage"],
        boundary=manifest["boundary"],
        validation=validation,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


def validate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate an external replication kit.")
    parser.add_argument("--kit-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--run-commands", action="store_true")
    args = parser.parse_args(argv)
    validation = validate_replication_kit(
        args.kit_dir,
        repo_root=args.repo_root.resolve() if args.repo_root is not None else None,
        run_commands=bool(args.run_commands),
    )
    emit_validation_result(validation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
