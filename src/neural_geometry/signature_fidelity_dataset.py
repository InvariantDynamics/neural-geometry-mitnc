from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.cyclic_tomology_open_registry import (
    OPEN_REGISTRY_CLAIM_CLASSIFICATION,
    OPEN_REGISTRY_SCHEMA_VERSION,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION = "sno.signature_fidelity_dataset.v0"
SIGNATURE_FIDELITY_DATASET_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_DATASET_CONTRACT"
SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION = "metadata_dataset_not_benchmark_claim"
SIGNATURE_FIDELITY_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_dataset_validation.v0"
SIGNATURE_FIDELITY_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_DATASET_VALIDATION"
SIGNATURE_FIDELITY_VALIDATION_CLAIM_CLASSIFICATION = "metadata_dataset_validation_not_benchmark_claim"

ALLOWED_SPLIT_ROLES = {
    "UNASSIGNED",
    "METRIC_TRAINING",
    "CALIBRATION",
    "PRIMARY_EVALUATION",
    "REPLICATION",
}

PROHIBITED_DATASET_KEYS = {
    "prompt_text",
    "raw_prompt",
    "raw_prompts",
    "activation",
    "activations",
    "activation_tensor",
    "hidden_state",
    "hidden_states",
    "logit",
    "logits",
    "raw_logits",
    "top_tokens",
    "top_token_rows",
    "metric_array",
    "metric_arrays",
    "distance_matrix",
    "distance_matrices",
    "model_output",
    "model_outputs",
    "safetensors_payload",
    "behavior_jsonl",
}


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fidelity_target_for_status(status: str) -> dict[str, Any]:
    if status in {"known_compatible", "mixed_compatible"}:
        label = "current_frame_compatible"
    elif status == "ambiguous_low_margin":
        label = "ambiguous_frame_compatibility"
    elif status == "novel_candidate":
        label = "novel_or_unmodeled_signature"
    else:
        label = "insufficient_evidence"
    return {
        "target_name": "diagnostic_signature_fidelity_class",
        "target_kind": "diagnostic_label_from_ostr_status",
        "label": label,
        "source_open_set_status": status,
        "label_source": "open_tomology_registry.structural_signatures[].open_set_status",
        "not_ground_truth": True,
    }


def uncertainty_for_signature(row: dict[str, Any]) -> dict[str, Any]:
    frames = [frame for frame in row.get("compatible_frames", []) if isinstance(frame, dict)]
    scores = [float(frame.get("compatibility", 0.0)) for frame in frames]
    top = scores[0] if scores else None
    second = scores[1] if len(scores) > 1 else None
    margin = None if top is None or second is None else top - second
    status = str(row.get("open_set_status"))
    if status in {"novel_candidate", "insufficient_evidence"}:
        confidence = "very_low"
    elif status == "ambiguous_low_margin" or (margin is not None and margin <= 0.15):
        confidence = "low"
    elif top is not None and top >= 0.75:
        confidence = "medium"
    else:
        confidence = "low"
    return {
        "confidence": confidence,
        "top_compatibility": top,
        "second_compatibility": second,
        "compatibility_margin": margin,
        "novelty_reason_count": len(row.get("novelty_reasons", []) or []),
        "abstain_from_authority": True,
    }


def feature_values(row: dict[str, Any]) -> dict[str, Any]:
    raw_signature = row.get("structural_signature")
    signature: dict[str, Any] = raw_signature if isinstance(raw_signature, dict) else {}
    raw_residual = row.get("residual_indicators")
    residual: dict[str, Any] = raw_residual if isinstance(raw_residual, dict) else {}
    frames = [frame for frame in row.get("compatible_frames", []) if isinstance(frame, dict)]
    top_frame: dict[str, Any] = frames[0] if frames else {}
    return {
        "structural_signature": {
            "primary_pattern": signature.get("primary_pattern"),
            "first_dominant_frame": signature.get("first_dominant_frame"),
            "last_dominant_frame": signature.get("last_dominant_frame"),
            "best_layer_index": signature.get("best_layer_index"),
            "best_full_r2": signature.get("best_full_r2"),
            "best_cross_validated_r2": signature.get("best_cross_validated_r2"),
            "best_unexplained_residual_share": signature.get("best_unexplained_residual_share"),
            "layer_count": signature.get("layer_count"),
            "metric_row_count": signature.get("metric_row_count"),
        },
        "compatibility": {
            "top_frame_id": top_frame.get("frame_id"),
            "top_compatibility": top_frame.get("compatibility"),
            "compatible_frame_count": len(frames),
        },
        "residual": residual,
        "open_set": {
            "open_set_status": row.get("open_set_status"),
            "novelty_reasons": row.get("novelty_reasons", []),
        },
    }


def dataset_row(row: dict[str, Any], *, source_registry_hash: str, split_role: str) -> dict[str, Any]:
    if split_role not in ALLOWED_SPLIT_ROLES:
        raise ValueError(f"unsupported split role: {split_role}")
    source_signature_id = str(row.get("signature_id"))
    row_source = {
        "source_signature_id": source_signature_id,
        "source_registry_sha256": source_registry_hash,
        "source_refs": row.get("source_refs"),
    }
    return {
        "row_id": f"signature_fidelity__{source_signature_id}",
        "source_signature_id": source_signature_id,
        "source_registry_sha256": source_registry_hash,
        "row_provenance_hash": stable_hash(row_source),
        "model_key": row.get("model_key"),
        "prompt_set_id": row.get("prompt_set_id"),
        "concept_family": row.get("concept_family"),
        "leakage_group_id": "__".join(
            str(part)
            for part in [source_registry_hash[:16], row.get("model_key"), row.get("prompt_set_id"), row.get("concept_family")]
        ),
        "split_role": split_role,
        "feature_family_values": feature_values(row),
        "target": fidelity_target_for_status(str(row.get("open_set_status"))),
        "uncertainty": uncertainty_for_signature(row),
        "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    }


def build_signature_fidelity_dataset(registry: dict[str, Any], *, source_registry_hash: str, split_role: str = "UNASSIGNED") -> dict[str, Any]:
    rows = [
        dataset_row(row, source_registry_hash=source_registry_hash, split_role=split_role)
        for row in registry.get("structural_signatures", [])
        if isinstance(row, dict)
    ]
    return {
        "schema_version": SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": SIGNATURE_FIDELITY_DATASET_EVIDENCE_CLASS,
        "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
        "dataset_id": f"signature_fidelity_dataset_{source_registry_hash[:16]}",
        "source_registry_schema_version": registry.get("schema_version"),
        "source_registry_claim_classification": registry.get("claim_classification"),
        "source_registry_sha256": source_registry_hash,
        "row_count": len(rows),
        "feature_families": ["structural_signature", "compatibility", "residual", "open_set"],
        "target_definition": {
            "target_name": "diagnostic_signature_fidelity_class",
            "target_kind": "diagnostic_label_from_ostr_status",
            "label_source": "open_tomology_registry.structural_signatures[].open_set_status",
            "allowed_labels": [
                "current_frame_compatible",
                "ambiguous_frame_compatibility",
                "novel_or_unmodeled_signature",
                "insufficient_evidence",
            ],
            "not_ground_truth": True,
        },
        "split_policy": {
            "split_strategy": "contract_only_unassigned_by_default",
            "allowed_split_roles": sorted(ALLOWED_SPLIT_ROLES),
            "leakage_group_fields": ["source_registry_sha256", "model_key", "prompt_set_id", "concept_family"],
            "random_row_splits_allowed": False,
        },
        "baseline_registry": [
            {"baseline_id": "majority_class", "status": "planned"},
            {"baseline_id": "scalar_threshold", "status": "planned"},
            {"baseline_id": "logistic_regression", "status": "planned"},
            {"baseline_id": "gradient_boosted_trees", "status": "planned"},
        ],
        "rows": rows,
        "limitations": [
            "metadata-only derivative dataset contract over OSTR signatures; not benchmark evidence",
            "targets are diagnostic labels from OSTR epistemic statuses, not true latent geometry labels",
            "does not train, evaluate, calibrate, or certify a surrogate observer",
            "does not include raw prompt text, logits, activations, hidden states, tensors, top-token rows, distance matrices, metric arrays, W&B internals, or model weights",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def _walk_for_prohibited_keys(value: Any, path: str = "") -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}" if path else key_text
            if key_text.lower() in PROHIBITED_DATASET_KEYS:
                findings.append(child_path)
            findings.extend(_walk_for_prohibited_keys(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(_walk_for_prohibited_keys(child, f"{path}[{index}]"))
    return findings


def validate_signature_fidelity_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if dataset.get("schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if dataset.get("evidence_class") != SIGNATURE_FIDELITY_DATASET_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if dataset.get("claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if dataset.get("source_registry_schema_version") != OPEN_REGISTRY_SCHEMA_VERSION:
        errors.append("invalid_source_registry_schema_version")
    if dataset.get("source_registry_claim_classification") != OPEN_REGISTRY_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_registry_claim_classification")
    rows = dataset.get("rows")
    if not isinstance(rows, list) or not rows:
        errors.append("missing_rows")
        rows = []
    if dataset.get("row_count") != len(rows):
        errors.append("row_count_mismatch")
    raw_split_policy = dataset.get("split_policy")
    split_policy: dict[str, Any] = raw_split_policy if isinstance(raw_split_policy, dict) else {}
    if split_policy.get("random_row_splits_allowed") is not False:
        errors.append("random_row_splits_not_explicitly_forbidden")
    raw_target_definition = dataset.get("target_definition")
    target_definition: dict[str, Any] = raw_target_definition if isinstance(raw_target_definition, dict) else {}
    if not target_definition.get("not_ground_truth"):
        errors.append("target_definition_must_be_not_ground_truth")
    row_ids: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            errors.append("invalid_row_type")
            continue
        required = [
            "row_id",
            "source_signature_id",
            "source_registry_sha256",
            "row_provenance_hash",
            "leakage_group_id",
            "split_role",
            "feature_family_values",
            "target",
            "uncertainty",
            "claim_classification",
        ]
        if not all(key in row for key in required):
            errors.append("incomplete_row")
        if row.get("row_id") in row_ids:
            errors.append("duplicate_row_id")
        row_ids.add(str(row.get("row_id")))
        if row.get("split_role") not in ALLOWED_SPLIT_ROLES:
            errors.append("invalid_row_split_role")
        if row.get("claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
            errors.append("invalid_row_claim_classification")
        if not row.get("target", {}).get("not_ground_truth"):
            errors.append("row_target_must_be_not_ground_truth")
        if not row.get("uncertainty", {}).get("abstain_from_authority"):
            errors.append("row_uncertainty_must_abstain_from_authority")
    prohibited_keys = _walk_for_prohibited_keys(dataset)
    combined = json.dumps(dataset, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": SIGNATURE_FIDELITY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": SIGNATURE_FIDELITY_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": SIGNATURE_FIDELITY_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "row_count": len(rows),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only dataset contract shape and raw-payload exclusion only",
            "does not validate benchmark evidence, surrogate observer quality, calibration, or scientific claims",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only signature/fidelity dataset contract from OSTR.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--open-registry", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split-role", choices=sorted(ALLOWED_SPLIT_ROLES), default="UNASSIGNED")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    registry_path = Path(args.open_registry).resolve()
    registry_hash = file_sha256(registry_path)
    dataset = build_signature_fidelity_dataset(load_json(registry_path), source_registry_hash=registry_hash, split_role=args.split_role)
    write_json(output, dataset)
    validation = validate_signature_fidelity_dataset(dataset)
    print(json.dumps({"dataset": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only signature/fidelity dataset contract.")
    parser.add_argument("--dataset", required=True, type=Path)
    dataset = load_json(Path(parser.parse_args(argv).dataset).resolve())
    validation = validate_signature_fidelity_dataset(dataset)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
