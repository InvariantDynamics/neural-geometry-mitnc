from __future__ import annotations

import argparse
import ast
import importlib
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result


MATURITY_LEDGER_SCHEMA_VERSION = "sno.project_maturity_ledger.v1"
SURFACE_REGISTRY_SCHEMA_VERSION = "sno.executable_surface_registry.v1"
PROJECT_GOVERNANCE_VALIDATION_SCHEMA_VERSION = "sno.project_governance_validation.v1"
MATURITY_STATES = {
    "planned",
    "implemented",
    "validated",
    "executed",
    "gated",
    "failed",
    "historical",
    "deprecated",
}
SURFACE_CLASSIFICATIONS = {"supported", "reference_only", "archived"}
ENTRY_KINDS = {"software", "measurement", "experiment", "evidence", "product", "future_branch"}
IDENTIFIER_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")
ROOT_SURFACE_SUFFIXES = {".py", ".sh"}


def _repo_ref_error(repo_root: Path, reference: object) -> str | None:
    if not isinstance(reference, str) or not reference:
        return "empty_reference"
    path_text = reference.split("#", 1)[0]
    path = Path(path_text)
    if path.is_absolute() or ".." in path.parts:
        return "reference_must_be_repo_relative"
    resolved_root = repo_root.resolve()
    resolved = (resolved_root / path).resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        return "reference_escapes_repo"
    if not resolved.exists():
        return "reference_not_found"
    return None


def validate_maturity_ledger(payload: dict[str, Any], *, repo_root: Path) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema_version") != MATURITY_LEDGER_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if payload.get("evidence_class") != "PROJECT_GOVERNANCE_CONTRACT":
        errors.append("invalid_evidence_class")
    if payload.get("claim_classification") != "maturity_ledger_not_scientific_evidence":
        errors.append("invalid_claim_classification")
    if not isinstance(payload.get("ledger_id"), str) or not IDENTIFIER_PATTERN.fullmatch(payload["ledger_id"]):
        errors.append("invalid_ledger_id")
    if payload.get("raw_payloads_inspected") is not False:
        errors.append("raw_payloads_inspected_must_be_false")
    coverage = payload.get("coverage")
    expected_coverage = {
        "mode": "major_surface_snapshot",
        "exhaustive_entry_points": False,
        "exhaustive_artifacts": False,
        "exhaustive_scientific_claims": False,
    }
    if coverage != expected_coverage:
        errors.append("invalid_coverage_policy")
    claim_policy = payload.get("claim_policy")
    if not isinstance(claim_policy, dict) or claim_policy.get("state_does_not_imply_scientific_validity") is not True:
        errors.append("invalid_claim_policy")
    elif not isinstance(claim_policy.get("default_blocked_claims"), list) or not claim_policy["default_blocked_claims"]:
        errors.append("missing_default_blocked_claims")
    if set(payload.get("allowed_states", [])) != MATURITY_STATES:
        errors.append("invalid_allowed_states")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        entries = []
        errors.append("missing_entries")
    entry_ids: list[str] = []
    state_counts = {state: 0 for state in sorted(MATURITY_STATES)}
    for index, entry in enumerate(entries):
        prefix = f"entry_{index}"
        if not isinstance(entry, dict):
            errors.append(f"{prefix}_not_object")
            continue
        entry_id = entry.get("entry_id")
        if not isinstance(entry_id, str) or not IDENTIFIER_PATTERN.fullmatch(entry_id):
            errors.append(f"{prefix}_invalid_entry_id")
        else:
            entry_ids.append(entry_id)
            prefix = entry_id
        if entry.get("kind") not in ENTRY_KINDS:
            errors.append(f"{prefix}_invalid_kind")
        states = entry.get("states")
        if not isinstance(states, list) or not states or any(not isinstance(state, str) for state in states):
            errors.append(f"{prefix}_invalid_states")
            states = []
        state_set = set(states)
        if len(state_set) != len(states):
            errors.append(f"{prefix}_duplicate_states")
        unknown_states = state_set - MATURITY_STATES
        if unknown_states:
            errors.append(f"{prefix}_unknown_states")
        for state in state_set & MATURITY_STATES:
            state_counts[state] += 1
        if "planned" in state_set and len(state_set) != 1:
            errors.append(f"{prefix}_planned_must_be_exclusive")
        if "validated" in state_set and "implemented" not in state_set:
            errors.append(f"{prefix}_validated_requires_implemented")
        if "gated" in state_set and "executed" not in state_set:
            errors.append(f"{prefix}_gated_requires_executed")
        if "failed" in state_set and "gated" not in state_set:
            errors.append(f"{prefix}_failed_requires_gated")
        if "deprecated" in state_set and "historical" not in state_set:
            errors.append(f"{prefix}_deprecated_requires_historical")
        if entry.get("scientific_claim_ready") is not False:
            errors.append(f"{prefix}_scientific_claim_ready_must_be_false")
        if not isinstance(entry.get("claim_boundary"), str) or not entry["claim_boundary"]:
            errors.append(f"{prefix}_missing_claim_boundary")
        commands = entry.get("validation_commands")
        if not isinstance(commands, list) or any(not isinstance(command, str) or not command for command in commands):
            errors.append(f"{prefix}_invalid_validation_commands")
            commands = []
        if "validated" in state_set and not commands:
            errors.append(f"{prefix}_validated_without_command")
        references = entry.get("artifact_refs")
        if not isinstance(references, list) or not references:
            errors.append(f"{prefix}_missing_artifact_refs")
            references = []
        for reference in references:
            reference_error = _repo_ref_error(repo_root, reference)
            if reference_error:
                errors.append(f"{prefix}_{reference_error}")
        blockers = entry.get("blockers")
        if not isinstance(blockers, list) or any(not isinstance(blocker, str) or not blocker for blocker in blockers):
            errors.append(f"{prefix}_invalid_blockers")
            blockers = []
        if ("planned" in state_set or "failed" in state_set) and not blockers:
            errors.append(f"{prefix}_state_requires_blocker")
    if len(entry_ids) != len(set(entry_ids)):
        errors.append("duplicate_entry_ids")
    return {
        "schema_version": "sno.project_maturity_ledger_validation.v1",
        "evidence_class": "PROJECT_GOVERNANCE_CONTRACT_VALIDATION",
        "claim_classification": "maturity_ledger_validation_not_scientific_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "entry_count": len(entries),
        "state_counts": state_counts,
    }


def _load_project_scripts(repo_root: Path, source: object) -> dict[str, str]:
    source_error = _repo_ref_error(repo_root, source)
    if source_error:
        raise ValueError(f"invalid project-script source: {source_error}")
    payload = tomllib.loads((repo_root / str(source)).read_text())
    scripts = payload.get("project", {}).get("scripts")
    if not isinstance(scripts, dict) or not scripts:
        raise ValueError("pyproject project.scripts must be a non-empty table")
    return {str(name): str(target) for name, target in scripts.items()}


def _entrypoint_import_errors(scripts: dict[str, str]) -> list[str]:
    errors: list[str] = []
    for name, target in sorted(scripts.items()):
        if ":" not in target:
            errors.append(f"{name}:invalid_target")
            continue
        module_name, attribute_name = target.split(":", 1)
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - the report must preserve all import failures
            errors.append(f"{name}:import_failed:{type(exc).__name__}")
            continue
        attribute = getattr(module, attribute_name, None)
        if not callable(attribute):
            errors.append(f"{name}:target_not_callable")
    return errors


def _tracked_paths(repo_root: Path) -> set[str]:
    completed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    )
    return {item.decode("utf-8") for item in completed.stdout.split(b"\0") if item}


def _module_has_public_main(path: Path) -> bool:
    tree = ast.parse(path.read_text())
    return any(
        isinstance(node, ast.FunctionDef) and (node.name == "main" or node.name.endswith("_main"))
        for node in tree.body
    )


def discover_file_surfaces(repo_root: Path, scripts: dict[str, str]) -> set[str]:
    tracked_paths = _tracked_paths(repo_root)
    surfaces: set[str] = set()
    entrypoint_modules = {target.split(":", 1)[0] for target in scripts.values() if ":" in target}
    for relative_path in tracked_paths:
        path = Path(relative_path)
        if path.suffix not in ROOT_SURFACE_SUFFIXES:
            continue
        if len(path.parts) == 1 or path.parts[0] == "scripts":
            surfaces.add(relative_path)
            continue
        if path.parts[0] not in {"src", "tests"}:
            surfaces.add(relative_path)
            continue
        if path.parts[:2] == ("src", "neural_geometry"):
            module_name = "neural_geometry." + path.stem
            if module_name not in entrypoint_modules and _module_has_public_main(repo_root / path):
                surfaces.add(relative_path)
    return surfaces


def _fenced_command_names(path: Path) -> set[str]:
    names: set[str] = set()
    in_fence = False
    for line in path.read_text().splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            names.update(re.findall(r"\bng-[a-z0-9-]+\b", line))
    return names


def validate_surface_registry(payload: dict[str, Any], *, repo_root: Path) -> dict[str, Any]:
    errors: list[str] = []
    undocumented_commands: list[str] = []
    if payload.get("schema_version") != SURFACE_REGISTRY_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if payload.get("evidence_class") != "EXECUTABLE_SURFACE_GOVERNANCE_CONTRACT":
        errors.append("invalid_evidence_class")
    if payload.get("claim_classification") != "surface_support_not_scientific_validity":
        errors.append("invalid_claim_classification")
    if set(payload.get("allowed_classifications", [])) != SURFACE_CLASSIFICATIONS:
        errors.append("invalid_allowed_classifications")

    package_group = payload.get("package_entry_points")
    scripts: dict[str, str] = {}
    import_errors: list[str] = []
    if not isinstance(package_group, dict):
        errors.append("missing_package_entry_points")
    else:
        if package_group.get("classification") != "supported":
            errors.append("package_entry_points_must_be_supported")
        try:
            scripts = _load_project_scripts(repo_root, package_group.get("source"))
        except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
            errors.append(f"package_entry_points_unreadable:{type(exc).__name__}")
        if scripts:
            if package_group.get("expected_count") != len(scripts):
                errors.append("package_entry_point_count_mismatch")
            if package_group.get("mapping_sha256") != canonical_json_sha256(scripts):
                errors.append("package_entry_point_mapping_sha256_mismatch")
            if any(not name.startswith("ng-") for name in scripts):
                errors.append("package_entry_point_prefix_mismatch")
            import_errors = _entrypoint_import_errors(scripts)
            if import_errors:
                errors.append("package_entry_point_import_failure")
            contract_path = package_group.get("canonical_command_contract")
            contract_error = _repo_ref_error(repo_root, contract_path)
            if contract_error:
                errors.append(f"canonical_command_contract_{contract_error}")
            else:
                documented_commands = _fenced_command_names(repo_root / str(contract_path))
                undocumented_commands = sorted(set(scripts) - documented_commands)
                if undocumented_commands:
                    errors.append("package_entry_point_command_contract_gap")
            documented_script_count = len(set(scripts) - set(undocumented_commands))
            if package_group.get("documented_command_count") != documented_script_count:
                errors.append("package_entry_point_documented_count_mismatch")
        if not isinstance(package_group.get("claim_boundary"), str) or not package_group["claim_boundary"]:
            errors.append("package_entry_points_missing_claim_boundary")

    file_surfaces = payload.get("file_surfaces")
    if not isinstance(file_surfaces, list) or not file_surfaces:
        file_surfaces = []
        errors.append("missing_file_surfaces")
    registered_paths: list[str] = []
    surface_ids: list[str] = []
    classification_counts = {classification: 0 for classification in sorted(SURFACE_CLASSIFICATIONS)}
    for index, surface in enumerate(file_surfaces):
        prefix = f"surface_{index}"
        if not isinstance(surface, dict):
            errors.append(f"{prefix}_not_object")
            continue
        surface_id = surface.get("surface_id")
        if not isinstance(surface_id, str) or not IDENTIFIER_PATTERN.fullmatch(surface_id):
            errors.append(f"{prefix}_invalid_surface_id")
        else:
            surface_ids.append(surface_id)
            prefix = surface_id
        path = surface.get("path")
        if not isinstance(path, str) or not path:
            errors.append(f"{prefix}_invalid_path")
        else:
            registered_paths.append(path)
            prefix = path.replace("/", "_")
            reference_error = _repo_ref_error(repo_root, path)
            if reference_error:
                errors.append(f"{prefix}_{reference_error}")
        classification = surface.get("classification")
        if classification not in SURFACE_CLASSIFICATIONS:
            errors.append(f"{prefix}_invalid_classification")
        else:
            classification_counts[str(classification)] += 1
        if not isinstance(surface.get("rationale"), str) or not surface["rationale"]:
            errors.append(f"{prefix}_missing_rationale")
        if not isinstance(surface.get("invocation"), str) or not surface["invocation"]:
            errors.append(f"{prefix}_missing_invocation")
        if not isinstance(surface.get("claim_boundary"), str) or not surface["claim_boundary"]:
            errors.append(f"{prefix}_missing_claim_boundary")
        commands = surface.get("validation_commands")
        if not isinstance(commands, list) or any(not isinstance(command, str) or not command for command in commands):
            errors.append(f"{prefix}_invalid_validation_commands")
            commands = []
        if classification == "supported" and not commands:
            errors.append(f"{prefix}_supported_without_validation")
        if classification != "supported" and surface.get("invocation_authorized") is not False:
            errors.append(f"{prefix}_unsupported_surface_must_block_invocation")
    if len(surface_ids) != len(set(surface_ids)):
        errors.append("duplicate_surface_ids")
    discovered_paths = discover_file_surfaces(repo_root, scripts)
    registered_path_set = set(registered_paths)
    unregistered_paths = sorted(discovered_paths - registered_path_set)
    stale_registered_paths = sorted(registered_path_set - discovered_paths)
    if unregistered_paths or stale_registered_paths:
        errors.append("file_surface_inventory_mismatch")
    return {
        "schema_version": "sno.executable_surface_registry_validation.v1",
        "evidence_class": "EXECUTABLE_SURFACE_GOVERNANCE_VALIDATION",
        "claim_classification": "surface_registry_validation_not_scientific_validity",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "package_entry_point_count": len(scripts),
        "package_entry_point_import_error_count": len(import_errors),
        "package_entry_point_import_errors": import_errors,
        "package_entry_point_undocumented_command_count": len(undocumented_commands),
        "package_entry_point_undocumented_commands": undocumented_commands,
        "file_surface_count": len(file_surfaces),
        "unique_file_surface_count": len(set(registered_paths)),
        "unregistered_file_surfaces": unregistered_paths,
        "stale_registered_file_surfaces": stale_registered_paths,
        "classification_counts": classification_counts,
    }


def validate_project_governance(
    *,
    maturity_ledger: dict[str, Any],
    surface_registry: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    maturity = validate_maturity_ledger(maturity_ledger, repo_root=repo_root)
    surfaces = validate_surface_registry(surface_registry, repo_root=repo_root)
    return {
        "schema_version": PROJECT_GOVERNANCE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PROJECT_GOVERNANCE_CONTRACT_VALIDATION",
        "claim_classification": "project_governance_validation_not_scientific_evidence",
        "valid": bool(maturity["valid"] and surfaces["valid"]),
        "errors": [
            *[f"maturity:{error}" for error in maturity["errors"]],
            *[f"surfaces:{error}" for error in surfaces["errors"]],
        ],
        "maturity": maturity,
        "surfaces": surfaces,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate the project maturity ledger and executable surface registry.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--maturity-ledger",
        type=Path,
        default=Path("protocols/governance/project_maturity_ledger_v1.json"),
    )
    parser.add_argument(
        "--surface-registry",
        type=Path,
        default=Path("protocols/governance/executable_surface_registry_v1.json"),
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    maturity_path = args.maturity_ledger if args.maturity_ledger.is_absolute() else repo_root / args.maturity_ledger
    surface_path = args.surface_registry if args.surface_registry.is_absolute() else repo_root / args.surface_registry
    report = validate_project_governance(
        maturity_ledger=load_json_object(maturity_path),
        surface_registry=load_json_object(surface_path),
        repo_root=repo_root,
    )
    emit_validation_result(report)


if __name__ == "__main__":
    main()
