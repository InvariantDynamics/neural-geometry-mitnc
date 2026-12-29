from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import write_json
from neural_geometry.cyclic_tomology_open_registry import OPEN_REGISTRY_CLAIM_CLASSIFICATION, OPEN_REGISTRY_SCHEMA_VERSION
from neural_geometry.signature_fidelity_baseline_observer import TARGET_LABELS
from neural_geometry.signature_fidelity_dataset import (
    ALLOWED_SPLIT_ROLES,
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_EVIDENCE_CLASS,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    stable_hash,
    validate_signature_fidelity_dataset,
)
from neural_geometry.signature_fidelity_split_assignment import assign_signature_fidelity_splits, validate_split_assigned_dataset
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


SYNTHETIC_SIGNATURE_FIDELITY_SCHEMA_VERSION = "sno.signature_fidelity_synthetic_dataset.v0"
SYNTHETIC_SIGNATURE_FIDELITY_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SYNTHETIC_CONTROL_DATASET"
SYNTHETIC_SIGNATURE_FIDELITY_CLAIM_CLASSIFICATION = "synthetic_metadata_dataset_not_benchmark_claim"
SYNTHETIC_SIGNATURE_FIDELITY_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_synthetic_dataset_validation.v0"
SYNTHETIC_SIGNATURE_FIDELITY_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SYNTHETIC_CONTROL_DATASET_VALIDATION"
SYNTHETIC_SIGNATURE_FIDELITY_VALIDATION_CLAIM_CLASSIFICATION = "synthetic_metadata_dataset_validation_not_benchmark_claim"


STATUS_BY_LABEL = {
    "current_frame_compatible": "known_compatible",
    "ambiguous_frame_compatibility": "ambiguous_low_margin",
    "novel_or_unmodeled_signature": "novel_candidate",
    "insufficient_evidence": "insufficient_evidence",
}


def unit_float(seed: str, *, low: float = 0.0, high: float = 1.0) -> float:
    bucket = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:10], 16) / float(16**10 - 1)
    return low + (high - low) * bucket


def feature_template(label: str, index: int, seed: str) -> dict[str, Any]:
    jitter = unit_float(f"{seed}::{label}::{index}", low=-0.025, high=0.025)
    if label == "current_frame_compatible":
        top, second, residual, volatility, novelty, low_margin = 0.86 + jitter, 0.22, 0.08, 0.08, [], False
        primary = "cycle_stable"
    elif label == "ambiguous_frame_compatibility":
        top, second, residual, volatility, novelty, low_margin = 0.58 + jitter, 0.50, 0.28, 0.34, ["low_margin"], True
        primary = "frame_competition"
    elif label == "novel_or_unmodeled_signature":
        top, second, residual, volatility, novelty, low_margin = 0.29 + jitter, 0.24, 0.72, 0.78, ["high_residual", "unstable_transition"], False
        primary = "open_set_residual"
    else:
        top, second, residual, volatility, novelty, low_margin = 0.0, 0.0, 0.95, 0.92, ["missing_frame", "insufficient_signal"], False
        primary = "insufficient_signal"
    best_full_r2 = max(0.0, min(1.0, top - residual * 0.15))
    return {
        "structural_signature": {
            "primary_pattern": primary,
            "first_dominant_frame": "cycle_distance" if label == "current_frame_compatible" else "line_distance",
            "last_dominant_frame": "cycle_distance" if label in {"current_frame_compatible", "ambiguous_frame_compatibility"} else "residual_frame",
            "best_layer_index": index % 24,
            "best_full_r2": round(best_full_r2, 6),
            "best_cross_validated_r2": round(max(0.0, best_full_r2 - 0.05), 6),
            "best_unexplained_residual_share": round(residual, 6),
            "layer_count": 2 + (index % 4),
            "metric_row_count": 4 + (index % 5),
        },
        "compatibility": {
            "top_frame_id": "synthetic_primary_frame",
            "top_compatibility": round(max(0.0, min(1.0, top)), 6),
            "compatible_frame_count": 2 if label == "ambiguous_frame_compatibility" else (1 if label != "insufficient_evidence" else 0),
        },
        "residual": {
            "best_unexplained_residual_share": round(residual, 6),
            "low_margin_competition_present": low_margin,
            "transition_volatility": round(volatility, 6),
        },
        "open_set": {
            "open_set_status": STATUS_BY_LABEL[label],
            "novelty_reasons": novelty,
        },
        "uncertainty": {
            "confidence": "medium" if label == "current_frame_compatible" else "low",
            "top_compatibility": round(max(0.0, min(1.0, top)), 6) if label != "insufficient_evidence" else None,
            "second_compatibility": round(max(0.0, min(1.0, second)), 6) if label != "insufficient_evidence" else None,
            "compatibility_margin": round(max(0.0, top - second), 6) if label != "insufficient_evidence" else None,
            "novelty_reason_count": len(novelty),
            "abstain_from_authority": True,
        },
    }


def synthetic_row(*, label: str, index: int, source_hash: str, seed: str) -> dict[str, Any]:
    features = feature_template(label, index, seed)
    source_signature_id = f"synthetic_{label}_{index:04d}"
    model_key = f"synthetic-model-{index % 3}"
    prompt_set_id = f"synthetic_prompt_set_{index % 5}"
    concept_family = f"synthetic_{label}_family_{index % 4}"
    provenance = {
        "source_signature_id": source_signature_id,
        "source_registry_sha256": source_hash,
        "seed": seed,
        "label": label,
        "index": index,
    }
    return {
        "row_id": f"signature_fidelity__{source_signature_id}",
        "source_signature_id": source_signature_id,
        "source_registry_sha256": source_hash,
        "row_provenance_hash": stable_hash(provenance),
        "model_key": model_key,
        "prompt_set_id": prompt_set_id,
        "concept_family": concept_family,
        "leakage_group_id": f"synthetic_group__{label}__{index // 2:04d}",
        "split_role": "UNASSIGNED",
        "feature_family_values": {
            "structural_signature": features["structural_signature"],
            "compatibility": features["compatibility"],
            "residual": features["residual"],
            "open_set": features["open_set"],
        },
        "target": {
            "target_name": "diagnostic_signature_fidelity_class",
            "target_kind": "synthetic_diagnostic_label_control",
            "label": label,
            "source_open_set_status": STATUS_BY_LABEL[label],
            "label_source": "synthetic_signature_fidelity_control_generator",
            "not_ground_truth": True,
        },
        "uncertainty": features["uncertainty"],
        "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    }


def build_synthetic_signature_fidelity_dataset(*, count_per_label: int = 12, seed: str = "synthetic_signature_fidelity_v0", assign_splits: bool = False) -> dict[str, Any]:
    if count_per_label < 2:
        raise ValueError("count_per_label must be at least 2")
    source_hash = hashlib.sha256(f"{seed}::{count_per_label}".encode("utf-8")).hexdigest()
    rows = [
        synthetic_row(label=label, index=label_index * count_per_label + offset, source_hash=source_hash, seed=seed)
        for label_index, label in enumerate(TARGET_LABELS)
        for offset in range(count_per_label)
    ]
    dataset = {
        "schema_version": SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": SIGNATURE_FIDELITY_DATASET_EVIDENCE_CLASS,
        "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
        "dataset_id": f"synthetic_signature_fidelity_dataset_{source_hash[:16]}",
        "source_registry_schema_version": OPEN_REGISTRY_SCHEMA_VERSION,
        "source_registry_claim_classification": OPEN_REGISTRY_CLAIM_CLASSIFICATION,
        "source_registry_sha256": source_hash,
        "row_count": len(rows),
        "feature_families": ["structural_signature", "compatibility", "residual", "open_set"],
        "target_definition": {
            "target_name": "diagnostic_signature_fidelity_class",
            "target_kind": "synthetic_diagnostic_label_control",
            "label_source": "synthetic_signature_fidelity_control_generator",
            "allowed_labels": TARGET_LABELS,
            "not_ground_truth": True,
        },
        "split_policy": {
            "split_strategy": "synthetic_grouped_control_unassigned_by_default",
            "allowed_split_roles": sorted(ALLOWED_SPLIT_ROLES),
            "leakage_group_fields": ["synthetic_label", "synthetic_pair_index"],
            "random_row_splits_allowed": False,
        },
        "synthetic_control": {
            "schema_version": SYNTHETIC_SIGNATURE_FIDELITY_SCHEMA_VERSION,
            "evidence_class": SYNTHETIC_SIGNATURE_FIDELITY_EVIDENCE_CLASS,
            "claim_classification": SYNTHETIC_SIGNATURE_FIDELITY_CLAIM_CLASSIFICATION,
            "seed": seed,
            "count_per_label": count_per_label,
            "labels": TARGET_LABELS,
            "known_signal_type": "separable_metadata_feature_control",
            "random_row_splits_used": False,
        },
        "baseline_registry": [
            {"baseline_id": "majority_class", "status": "supported"},
            {"baseline_id": "scalar_threshold", "status": "supported"},
            {"baseline_id": "nearest_centroid_metadata", "status": "supported"},
            {"baseline_id": "mfkan_basis_torch_mlp_v0", "status": "diagnostic_candidate"},
        ],
        "rows": rows,
        "limitations": [
            "synthetic metadata-only signature/fidelity control dataset; not benchmark evidence",
            "targets are generator labels for positive/control plumbing, not true latent geometry labels",
            "feature separability is intentionally injected and must not be treated as model-activation evidence",
            "does not include raw prompt text, logits, activations, hidden states, tensors, top-token rows, distance matrices, metric arrays, W&B internals, or model weights",
            "does not validate SNO, topology recovery, DSSM behavior, H1, H2, steering, or production readiness",
        ],
    }
    return assign_signature_fidelity_splits(dataset, seed=f"{seed}::splits") if assign_splits else dataset


def validate_synthetic_signature_fidelity_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    dataset_validation = validate_signature_fidelity_dataset(dataset)
    if not dataset_validation.get("valid"):
        errors.append("dataset_contract_invalid")
    raw_control = dataset.get("synthetic_control")
    control: dict[str, Any] = raw_control if isinstance(raw_control, dict) else {}
    if control.get("schema_version") != SYNTHETIC_SIGNATURE_FIDELITY_SCHEMA_VERSION:
        errors.append("missing_or_invalid_synthetic_control_schema")
    if control.get("claim_classification") != SYNTHETIC_SIGNATURE_FIDELITY_CLAIM_CLASSIFICATION:
        errors.append("invalid_synthetic_control_claim_classification")
    if control.get("random_row_splits_used") is not False:
        errors.append("random_row_splits_must_not_be_used")
    rows = [row for row in dataset.get("rows", []) if isinstance(row, dict)]
    counts = {label: 0 for label in TARGET_LABELS}
    for row in rows:
        label = str(row.get("target", {}).get("label"))
        if label in counts:
            counts[label] += 1
    if any(count == 0 for count in counts.values()):
        errors.append("missing_label_coverage")
    split_validation: dict[str, Any] | None = None
    if "split_assignment" in dataset:
        split_validation = validate_split_assigned_dataset(dataset)
        if not split_validation.get("valid"):
            errors.append("split_assignment_invalid")
    return {
        "schema_version": SYNTHETIC_SIGNATURE_FIDELITY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": SYNTHETIC_SIGNATURE_FIDELITY_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": SYNTHETIC_SIGNATURE_FIDELITY_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "row_count": len(rows),
        "label_counts": counts,
        "dataset_validation_valid": dataset_validation.get("valid"),
        "split_validation_valid": None if split_validation is None else split_validation.get("valid"),
        "limitations": [
            "validates synthetic metadata control dataset shape only",
            "does not validate surrogate quality, calibration, benchmark evidence, or scientific claims",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a synthetic metadata-only signature/fidelity control dataset.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count-per-label", type=int, default=12)
    parser.add_argument("--seed", default="synthetic_signature_fidelity_v0")
    parser.add_argument("--assign-splits", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    dataset = build_synthetic_signature_fidelity_dataset(count_per_label=int(args.count_per_label), seed=str(args.seed), assign_splits=bool(args.assign_splits))
    write_json(output, dataset)
    validation = validate_synthetic_signature_fidelity_dataset(dataset)
    print(json.dumps({"dataset": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a synthetic metadata-only signature/fidelity control dataset.")
    parser.add_argument("--dataset", required=True, type=Path)
    validation = validate_synthetic_signature_fidelity_dataset(json.loads(Path(parser.parse_args(argv).dataset).read_text()))
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
