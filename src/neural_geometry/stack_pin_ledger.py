"""Cross-stack pin/digest ledger and clean-checkout validation matrix.

This module records immutable stack revision metadata and produces deterministic
validation commands. It never executes shell commands itself; callers and CI own
execution and the returned plan is metadata-only.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Mapping

STACK_PIN_LEDGER_SCHEMA_VERSION = "sno.stack_pin_ledger.v1"
STACK_PIN_LEDGER_VALIDATION_SCHEMA_VERSION = "sno.stack_pin_ledger_validation.v1"
STACK_VALIDATION_MATRIX_SCHEMA_VERSION = "sno.stack_validation_matrix.v1"
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
DIGEST_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
REQUIRED_REPOSITORY_FIELDS = frozenset(
    {
        "repo_id",
        "repository",
        "default_relative_path",
        "main_commit",
        "role",
        "validation_commands",
    }
)


def load_stack_pin_ledger(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("stack pin ledger must be a JSON object")
    return payload


def _require_commit(value: Any, label: str) -> str:
    if not isinstance(value, str) or not COMMIT_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be a full lowercase 40-character Git commit")
    return value


def _require_digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or not DIGEST_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be a sha256-prefixed lowercase digest")
    return value


def validate_stack_pin_ledger(
    payload: Mapping[str, Any],
    *,
    ofs_adapter_repo: Path | None = None,
    ofs_runtime_repo: Path | None = None,
) -> dict[str, Any]:
    """Validate ledger structure and optionally verify OFS cross-repo pins."""
    errors: list[str] = []
    if payload.get("schema_version") != STACK_PIN_LEDGER_SCHEMA_VERSION:
        errors.append("unsupported_schema_version")
    if payload.get("authority") != "NO_AUTHORITY":
        errors.append("authority_must_be_NO_AUTHORITY")
    if not isinstance(payload.get("recorded_on"), str) or not payload.get("recorded_on"):
        errors.append("recorded_on_required")
    drift_policy = payload.get("drift_policy")
    if not isinstance(drift_policy, Mapping):
        errors.append("drift_policy_required")
    else:
        if drift_policy.get("fail_on_pin_mismatch") is not True:
            errors.append("fail_on_pin_mismatch_must_be_true")
        if drift_policy.get("fail_on_dirty_worktree") is not True:
            errors.append("fail_on_dirty_worktree_must_be_true")

    repositories = payload.get("repositories")
    repo_ids: list[str] = []
    if not isinstance(repositories, list) or not repositories:
        errors.append("repositories_required")
        repositories = []
    for index, repo in enumerate(repositories):
        label = f"repositories[{index}]"
        if not isinstance(repo, Mapping):
            errors.append(f"{label}_must_be_object")
            continue
        missing = sorted(REQUIRED_REPOSITORY_FIELDS - set(repo))
        if missing:
            errors.append(f"{label}_missing:{','.join(missing)}")
            continue
        repo_id = str(repo["repo_id"])
        if not repo_id or repo_id in repo_ids:
            errors.append(f"{label}_duplicate_or_empty_repo_id")
        repo_ids.append(repo_id)
        try:
            _require_commit(repo["main_commit"], f"{label}.main_commit")
        except ValueError:
            errors.append(f"{label}_invalid_main_commit")
        if not isinstance(repo.get("role"), str) or not repo["role"]:
            errors.append(f"{label}_role_required")
        commands = repo.get("validation_commands")
        if (
            not isinstance(commands, list)
            or not commands
            or any(not isinstance(command, str) or not command.strip() for command in commands)
        ):
            errors.append(f"{label}_validation_commands_required")

    adapter_pins = payload.get("ofs_adapter_pins")
    if adapter_pins is not None:
        if not isinstance(adapter_pins, Mapping):
            errors.append("ofs_adapter_pins_required")
        else:
            for key in ("neural_geometry_commit", "systems_resonance_commit"):
                try:
                    _require_commit(adapter_pins.get(key), f"ofs_adapter_pins.{key}")
                except ValueError:
                    errors.append(f"ofs_adapter_pins_invalid_{key}")

    runtime_selection = payload.get("ofs_runtime_active_selection")
    if runtime_selection is not None:
        if not isinstance(runtime_selection, Mapping):
            errors.append("ofs_runtime_active_selection_required")
        else:
            for key in ("distribution_name", "package_version", "wheel_filename"):
                if not isinstance(runtime_selection.get(key), str) or not runtime_selection.get(key):
                    errors.append(f"ofs_runtime_active_selection_missing_{key}")
            for key in ("wheel_archive_sha256", "sdist_archive_sha256", "package_tree_digest"):
                value = runtime_selection.get(key)
                if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
                    errors.append(f"ofs_runtime_active_selection_invalid_{key}")

    contract_digests = payload.get("contract_digests")
    if not isinstance(contract_digests, Mapping) or not contract_digests:
        errors.append("contract_digests_required")
    else:
        for key, value in contract_digests.items():
            try:
                _require_digest(value, f"contract_digests.{key}")
            except ValueError:
                errors.append(f"contract_digests_invalid_{key}")

    adapter_check: dict[str, Any] = {"checked": False}
    if ofs_adapter_repo is not None and isinstance(adapter_pins, Mapping):
        source_file = str(
            adapter_pins.get("source_file")
            or "src/observer_frame_system/adapters/neural_geometry.py"
        )
        pin_targets = {
            "neural_geometry_commit": (source_file, "NEURAL_GEOMETRY_COMMIT"),
            "systems_resonance_commit": (source_file, "SYSTEMS_RESONANCE_COMMIT"),
            "structural_observability_commit": (
                "src/observer_frame_system/adapters/structural_observability_v1.py",
                "STRUCTURAL_OBSERVABILITY_V1_COMMIT",
            ),
            "reliability_instrumentation_commit": (
                "src/observer_frame_system/adapters/reliability_instrumentation.py",
                "RELIABILITY_INSTRUMENTATION_COMMIT",
            ),
            "structural_spectrography_commit": (
                "src/observer_frame_system/adapters/structural_spectrography.py",
                "STRUCTURAL_SPECTROGRAPHY_COMMIT",
            ),
        }
        matches: dict[str, str | None] = {}
        checked_files: set[str] = set()
        for pin_key, (relative_path, constant_name) in pin_targets.items():
            expected = adapter_pins.get(pin_key)
            if expected is None:
                continue
            source_path = Path(ofs_adapter_repo) / relative_path
            if not source_path.is_file():
                errors.append(f"ofs_adapter_source_missing:{pin_key}")
                continue
            checked_files.add(str(source_path))
            text = source_path.read_text(encoding="utf-8")
            found = re.search(
                rf'^{constant_name}\s*=\s*"([0-9a-f]{{40}})"', text, re.MULTILINE
            )
            actual = found.group(1) if found else None
            matches[constant_name] = actual
            if actual != expected:
                errors.append(f"ofs_adapter_pin_mismatch:{constant_name}")
        adapter_check = {
            "checked": bool(matches),
            "source_files": sorted(checked_files),
            "actual": matches,
        }

    runtime_check: dict[str, Any] = {"checked": False}
    if ofs_runtime_repo is not None and isinstance(runtime_selection, Mapping):
        selection_path = Path(ofs_runtime_repo) / str(
            runtime_selection.get("selection_file") or "runtime/core-release-selection.v1.json"
        )
        if selection_path.is_file():
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            selected = selection.get("selected_core", {})
            actual = {
                "distribution_name": selected.get("distribution_name"),
                "package_version": selected.get("package_version"),
                "wheel_filename": selected.get("wheel_filename"),
                "wheel_archive_sha256": selected.get("wheel_archive_sha256"),
                "sdist_filename": selected.get("sdist_filename"),
                "sdist_archive_sha256": selected.get("sdist_archive_sha256"),
                "package_tree_digest": selected.get("package_tree_digest"),
            }
            comparisons = {
                key: actual.get(key) == runtime_selection.get(key)
                for key in (
                    "distribution_name",
                    "package_version",
                    "wheel_filename",
                    "wheel_archive_sha256",
                    "sdist_filename",
                    "sdist_archive_sha256",
                    "package_tree_digest",
                )
            }
            for key, matched in comparisons.items():
                if not matched:
                    errors.append(f"ofs_runtime_selection_mismatch:{key}")
            runtime_check = {
                "checked": True,
                "selection_file": str(selection_path),
                "actual": actual,
                "matched": comparisons,
            }

    return {
        "schema_version": STACK_PIN_LEDGER_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "repository_count": len(repositories),
        "repo_ids": repo_ids,
        "ofs_adapter_check": adapter_check,
        "ofs_runtime_selection_check": runtime_check,
    }


def detect_repository_drift(
    payload: Mapping[str, Any],
    repo_roots: Mapping[str, Path],
    *,
    expected_ref: str = "origin/main",
    require_clean: bool = True,
) -> dict[str, Any]:
    """Compare recorded ledger commits against local Git repositories."""
    errors: list[str] = []
    checked: dict[str, Any] = {}
    repositories = payload.get("repositories", [])
    if not isinstance(repositories, list):
        raise ValueError("ledger repositories must be a list")
    for repo in repositories:
        if not isinstance(repo, Mapping):
            continue
        repo_id = str(repo.get("repo_id", ""))
        if repo_id not in repo_roots:
            continue
        root = Path(repo_roots[repo_id]).expanduser().resolve()
        if not root.is_dir():
            errors.append(f"missing_repo:{repo_id}")
            continue
        ref_result = subprocess.run(
            ["git", "rev-parse", expected_ref],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_result.returncode != 0:
            errors.append(f"missing_ref:{repo_id}:{expected_ref}")
            actual_commit = None
        else:
            actual_commit = ref_result.stdout.strip()
            expected_commit = str(repo.get("main_commit"))
            match_policy = str(repo.get("commit_match_policy", "exact"))
            if match_policy == "exact":
                if actual_commit != expected_commit:
                    errors.append(f"main_commit_mismatch:{repo_id}")
            elif match_policy == "ancestor":
                ancestor_result = subprocess.run(
                    ["git", "merge-base", "--is-ancestor", expected_commit, actual_commit],
                    cwd=root,
                    check=False,
                )
                if ancestor_result.returncode != 0:
                    errors.append(f"main_commit_not_ancestor:{repo_id}")
            else:
                errors.append(f"invalid_commit_match_policy:{repo_id}")
        dirty = None
        if require_clean:
            status_result = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            if status_result.returncode != 0:
                errors.append(f"git_status_failed:{repo_id}")
            else:
                dirty = bool(status_result.stdout.strip())
                if dirty:
                    errors.append(f"dirty_worktree:{repo_id}")
        checked[repo_id] = {
            "expected_commit": repo.get("main_commit"),
            "actual_commit": actual_commit,
            "expected_ref": expected_ref,
            "dirty": dirty,
        }
    return {
        "schema_version": "sno.stack_pin_drift.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "checked_repositories": checked,
    }


def repository_roots_from_ledger(
    payload: Mapping[str, Any],
    base_directory: Path | str,
) -> dict[str, Path]:
    """Resolve each ledger repository's default relative path from a base directory."""

    repositories = payload.get("repositories")
    if not isinstance(repositories, list) or not repositories:
        raise ValueError("ledger repositories must be a non-empty list")
    base = Path(base_directory).expanduser().resolve()
    roots: dict[str, Path] = {}
    for repo in repositories:
        if not isinstance(repo, Mapping):
            raise ValueError("ledger repository entry must be an object")
        repo_id = str(repo.get("repo_id", ""))
        relative = str(repo.get("default_relative_path", "."))
        roots[repo_id] = (base / relative).resolve()
    return roots


def verify_stack_pin_ledger_clean(
    payload: Mapping[str, Any],
    base_directory: Path | str,
    *,
    expected_ref: str = "origin/main",
) -> dict[str, Any]:
    """Verify every ledger repository matches ``expected_ref`` and is clean."""

    roots = repository_roots_from_ledger(payload, base_directory)
    return detect_repository_drift(
        payload, roots, expected_ref=expected_ref, require_clean=True
    )


def validation_matrix_from_ledger(
    payload: Mapping[str, Any],
    *,
    repo_roots: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Return an ordered, metadata-only clean-checkout validation matrix."""
    repositories = payload.get("repositories")
    if not isinstance(repositories, list) or not repositories:
        raise ValueError("ledger repositories must be a non-empty list")
    matrix: list[dict[str, Any]] = []
    for repo in repositories:
        if not isinstance(repo, Mapping):
            raise ValueError("ledger repository entry must be an object")
        repo_id = str(repo["repo_id"])
        commands = repo.get("validation_commands")
        if not isinstance(commands, list) or not commands:
            raise ValueError(f"repository {repo_id} has no validation commands")
        root = str(repo_roots[repo_id]) if repo_roots and repo_id in repo_roots else None
        matrix.append(
            {
                "repo_id": repo_id,
                "repository": repo.get("repository"),
                "default_relative_path": repo.get("default_relative_path"),
                "resolved_root": root,
                "main_commit": repo.get("main_commit"),
                "validation_commands": [str(command) for command in commands],
            }
        )
    return {
        "schema_version": STACK_VALIDATION_MATRIX_SCHEMA_VERSION,
        "authority": "NO_AUTHORITY",
        "matrix": matrix,
        "execution_performed": False,
        "command_count": sum(len(item["validation_commands"]) for item in matrix),
    }
