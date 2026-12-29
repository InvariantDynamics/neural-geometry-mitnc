from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_dataset import (
    ALLOWED_SPLIT_ROLES,
    PROHIBITED_DATASET_KEYS,
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


SPLIT_ASSIGNMENT_SCHEMA_VERSION = "sno.signature_fidelity_split_assignment.v0"
SPLIT_ASSIGNMENT_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SPLIT_ASSIGNMENT_CONTRACT"
SPLIT_ASSIGNMENT_CLAIM_CLASSIFICATION = "metadata_split_assignment_not_benchmark_claim"
SPLIT_ASSIGNMENT_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_split_assignment_validation.v0"
SPLIT_ASSIGNMENT_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SPLIT_ASSIGNMENT_VALIDATION"
SPLIT_ASSIGNMENT_VALIDATION_CLAIM_CLASSIFICATION = "metadata_split_assignment_validation_not_benchmark_claim"

ROLE_ORDER = ["METRIC_TRAINING", "CALIBRATION", "PRIMARY_EVALUATION", "REPLICATION"]
DEFAULT_ROLE_WEIGHTS = {
    "METRIC_TRAINING": 50,
    "CALIBRATION": 20,
    "PRIMARY_EVALUATION": 20,
    "REPLICATION": 10,
}


def stable_bucket(value: str, *, seed: str) -> int:
    digest = hashlib.sha256(f"{seed}::{value}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % 100


def role_for_bucket(bucket: int, role_weights: dict[str, int]) -> str:
    cumulative = 0
    for role in ROLE_ORDER:
        cumulative += int(role_weights[role])
        if bucket < cumulative:
            return role
    return "REPLICATION"


def validate_role_weights(role_weights: dict[str, int]) -> None:
    if set(role_weights) != set(ROLE_ORDER):
        raise ValueError(f"split role weights must define exactly {ROLE_ORDER}")
    total = sum(int(value) for value in role_weights.values())
    if total != 100:
        raise ValueError(f"split role weights must sum to 100, got {total}")
    if any(int(value) < 0 for value in role_weights.values()):
        raise ValueError("split role weights must be non-negative")


def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        group = str(row.get("leakage_group_id") or row.get("row_id"))
        groups.setdefault(group, []).append(row)
    return groups


def assign_signature_fidelity_splits(
    dataset: dict[str, Any],
    *,
    seed: str = "signature_fidelity_split_v0",
    role_weights: dict[str, int] | None = None,
) -> dict[str, Any]:
    weights = dict(role_weights or DEFAULT_ROLE_WEIGHTS)
    validate_role_weights(weights)
    assigned = copy.deepcopy(dataset)
    rows = [row for row in assigned.get("rows", []) if isinstance(row, dict)]
    groups = group_rows(rows)
    group_assignments: dict[str, dict[str, Any]] = {}
    role_counts = {role: 0 for role in ROLE_ORDER}
    group_role_counts = {role: 0 for role in ROLE_ORDER}
    for group_id, group_rows_for_id in sorted(groups.items()):
        bucket = stable_bucket(group_id, seed=seed)
        role = role_for_bucket(bucket, weights)
        group_assignments[group_id] = {
            "split_role": role,
            "bucket": bucket,
            "row_count": len(group_rows_for_id),
        }
        group_role_counts[role] += 1
        for row in group_rows_for_id:
            row["split_role"] = role
            role_counts[role] += 1
    assigned["split_assignment"] = {
        "schema_version": SPLIT_ASSIGNMENT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": SPLIT_ASSIGNMENT_EVIDENCE_CLASS,
        "claim_classification": SPLIT_ASSIGNMENT_CLAIM_CLASSIFICATION,
        "strategy": "deterministic_hash_by_leakage_group_id",
        "seed": seed,
        "role_weights": {role: weights[role] for role in ROLE_ORDER},
        "row_count": len(rows),
        "group_count": len(groups),
        "role_counts": role_counts,
        "group_role_counts": group_role_counts,
        "random_row_splits_used": False,
        "group_assignments": group_assignments,
        "limitations": [
            "deterministic metadata split assignment only; not benchmark evidence",
            "split roles reduce obvious row-level leakage but do not prove independence of prompt families, model families, or report-generation lineage",
            "does not validate surrogate observer quality, calibration, SNO, topology recovery, behavior alignment, steering, or production readiness",
        ],
    }
    return assigned


def walk_for_prohibited_keys(value: Any, path: str = "") -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}" if path else key_text
            if key_text.lower() in PROHIBITED_DATASET_KEYS:
                findings.append(child_path)
            findings.extend(walk_for_prohibited_keys(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(walk_for_prohibited_keys(child, f"{path}[{index}]"))
    return findings


def validate_split_assigned_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    dataset_validation = validate_signature_fidelity_dataset(dataset)
    if dataset.get("schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_dataset_schema_version")
    if dataset.get("claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_dataset_claim_classification")
    if not dataset_validation.get("valid"):
        errors.append("dataset_contract_invalid")
    raw_assignment = dataset.get("split_assignment")
    assignment = raw_assignment if isinstance(raw_assignment, dict) else {}
    if assignment.get("schema_version") != SPLIT_ASSIGNMENT_SCHEMA_VERSION:
        errors.append("missing_or_invalid_split_assignment_schema_version")
    if assignment.get("evidence_class") != SPLIT_ASSIGNMENT_EVIDENCE_CLASS:
        errors.append("invalid_split_assignment_evidence_class")
    if assignment.get("claim_classification") != SPLIT_ASSIGNMENT_CLAIM_CLASSIFICATION:
        errors.append("invalid_split_assignment_claim_classification")
    if assignment.get("random_row_splits_used") is not False:
        errors.append("random_row_splits_must_not_be_used")
    rows = [row for row in dataset.get("rows", []) if isinstance(row, dict)]
    if assignment.get("row_count") != len(rows):
        errors.append("split_assignment_row_count_mismatch")
    groups = group_rows(rows)
    if assignment.get("group_count") != len(groups):
        errors.append("split_assignment_group_count_mismatch")
    roles_present = {str(row.get("split_role")) for row in rows}
    if "UNASSIGNED" in roles_present:
        errors.append("unassigned_rows_present")
    if not roles_present <= set(ROLE_ORDER):
        errors.append("invalid_assigned_split_role")
    for group_id, group_rows_for_id in groups.items():
        group_roles = {str(row.get("split_role")) for row in group_rows_for_id}
        if len(group_roles) != 1:
            errors.append("leakage_group_split_across_roles")
        raw_group_assignments = assignment.get("group_assignments")
        group_assignments = raw_group_assignments if isinstance(raw_group_assignments, dict) else {}
        raw_group_assignment = group_assignments.get(group_id)
        group_assignment = raw_group_assignment if isinstance(raw_group_assignment, dict) else {}
        if group_assignment.get("split_role") not in group_roles:
            errors.append("group_assignment_role_mismatch")
    role_counts = {role: 0 for role in ROLE_ORDER}
    for row in rows:
        role = str(row.get("split_role"))
        if role in role_counts:
            role_counts[role] += 1
    if assignment.get("role_counts") != role_counts:
        errors.append("split_assignment_role_counts_mismatch")
    prohibited_keys = walk_for_prohibited_keys(dataset)
    combined = json.dumps(dataset, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": SPLIT_ASSIGNMENT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": SPLIT_ASSIGNMENT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": SPLIT_ASSIGNMENT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "row_count": len(rows),
        "role_counts": role_counts,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates deterministic grouped split assignment shape only",
            "does not validate statistical independence, surrogate quality, calibration, benchmark evidence, or scientific claims",
        ],
    }


def parse_role_weights(value: str) -> dict[str, int]:
    weights = dict(DEFAULT_ROLE_WEIGHTS)
    if not value:
        return weights
    for item in value.split(","):
        role, raw_weight = item.split(":", 1)
        role = role.strip().upper()
        if role not in weights:
            raise ValueError(f"unsupported role weight key: {role}")
        weights[role] = int(raw_weight)
    validate_role_weights(weights)
    return weights


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Assign deterministic grouped split roles to a signature/fidelity dataset.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default="signature_fidelity_split_v0")
    parser.add_argument(
        "--role-weights",
        default="",
        help="Comma-separated ROLE:WEIGHT overrides summing to 100, e.g. METRIC_TRAINING:50,CALIBRATION:20,PRIMARY_EVALUATION:20,REPLICATION:10",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    dataset = load_json(Path(args.dataset).resolve())
    assigned = assign_signature_fidelity_splits(dataset, seed=str(args.seed), role_weights=parse_role_weights(str(args.role_weights)))
    write_json(output, assigned)
    validation = validate_split_assigned_dataset(assigned)
    print(json.dumps({"dataset": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate deterministic grouped split assignment for a signature/fidelity dataset.")
    parser.add_argument("--dataset", required=True, type=Path)
    dataset = load_json(Path(parser.parse_args(argv).dataset).resolve())
    validation = validate_split_assigned_dataset(dataset)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
