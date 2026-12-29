from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

CLUSTER_SCHEMA_VERSION = "sno.cluster_manifest.v0"
STATISTICAL_METADATA_SCHEMA_VERSION = "sno.statistical_metadata.v0"
DEFAULT_CLUSTERING_UNIT = "concept_exemplar_template_seed"
PROMPT_LEVEL_CLUSTERING_UNITS = {"prompt", "prompt_id", "individual_prompt"}
SPLIT_ROLES = {"METRIC_TRAINING", "CALIBRATION", "PRIMARY_EVALUATION", "REPLICATION"}
EVIDENCE_CLASSES = {
    "IMPLEMENTED",
    "PLANNED",
    "RESEARCH_HYPOTHESIS",
    "EXTERNAL_ANCHOR",
    "SPECULATIVE",
    "EXPLORATORY",
}
PERMUTATION_TEST_TYPES = {"DISTANCE_CORRELATION_PERMUTATION", "BLOCK_PERMUTATION", "CLUSTER_PERMUTATION"}
CORRECTION_METHODS = {"BONFERRONI", "BENJAMINI_HOCHBERG", "NONE"}
PROMPT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
CLUSTER_MANIFEST_FIELDS = {
    "schema_version",
    "cluster_id",
    "concept_family",
    "exemplar",
    "template_id",
    "seed",
    "split_role",
    "prompt_ids",
    "model_id",
    "frame_id",
    "clustering_unit",
    "evidence_class",
    "artifacts",
    "statistical_metadata",
}
STATISTICAL_METADATA_FIELDS = {
    "schema_version",
    "test_type",
    "permutation_count",
    "correction_method",
    "alpha",
    "effect_size_type",
    "clustering_unit",
    "confirmatory",
}
ARTIFACT_FIELDS = {"artifact_id", "artifact_kind", "path", "sha256", "shape"}
SUMMARY_ARTIFACT_KINDS = {
    "manifest",
    "hidden_state_summary",
    "distance_summary",
    "structure_recovery_report",
    "smoke_suite_summary",
    "cluster_manifest",
    "validation_report",
}
SENSITIVE_FIELD_NAMES = {
    "prompt",
    "prompts",
    "prompt_text",
    "prompt_texts",
    "raw_prompt",
    "raw_prompts",
    "activation",
    "activations",
    "activation_values",
    "raw_activation",
    "raw_activations",
    "tensor",
    "tensors",
    "hidden_states",
    "token_values",
}


def reject_unknown_fields(payload: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"{context} contains unsupported fields: {unknown}")


def reject_sensitive_fields(value: Any, *, path: str = "manifest") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            if key_text.lower() in SENSITIVE_FIELD_NAMES:
                raise ValueError(f"sensitive field is not allowed in cluster manifests: {path}.{key_text}")
            reject_sensitive_fields(child, path=f"{path}.{key_text}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_sensitive_fields(child, path=f"{path}[{index}]")


def stable_id(*parts: object, prefix: str) -> str:
    payload = json.dumps(list(parts), separators=(",", ":"), ensure_ascii=False)
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def stable_cluster_id(manifest: dict[str, Any]) -> str:
    return stable_id(
        manifest["concept_family"],
        manifest["exemplar"],
        manifest["template_id"],
        manifest["seed"],
        manifest["model_id"],
        manifest["frame_id"],
        prefix="cluster",
    )


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def require_string(payload: dict[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def require_int(payload: dict[str, Any], field: str) -> int:
    value = payload.get(field)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    return value


def validate_prompt_ids(prompt_ids: Any) -> None:
    if not isinstance(prompt_ids, list) or not prompt_ids:
        raise ValueError("prompt_ids must be a non-empty list")
    if any(not isinstance(prompt_id, str) or not prompt_id for prompt_id in prompt_ids):
        raise ValueError("prompt_ids must contain only non-empty strings")
    for prompt_id in prompt_ids:
        if not PROMPT_ID_PATTERN.fullmatch(prompt_id):
            raise ValueError(f"prompt_id is not a safe identifier: {prompt_id!r}")
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("prompt_ids must be unique within a cluster manifest")


def validate_artifacts(artifacts: Any) -> None:
    if artifacts is None:
        return
    if not isinstance(artifacts, list):
        raise ValueError("artifacts must be a list when present")
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError("artifact entry must be an object")
        reject_unknown_fields(artifact, ARTIFACT_FIELDS, "artifact")
        for field in ("artifact_id", "artifact_kind", "path", "sha256"):
            require_string(artifact, field)
        if artifact["artifact_kind"] not in SUMMARY_ARTIFACT_KINDS:
            raise ValueError(f"unsupported artifact_kind: {artifact['artifact_kind']!r}")
        checksum = artifact["sha256"]
        if len(checksum) != 64 or any(char not in "0123456789abcdef" for char in checksum):
            raise ValueError("artifact sha256 must be a lowercase 64-character hex digest")
        if "shape" in artifact:
            shape = artifact["shape"]
            if not isinstance(shape, list) or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in shape
            ):
                raise ValueError("artifact shape must be a list of non-negative integers")


def validate_statistical_metadata(metadata: dict[str, Any]) -> None:
    reject_unknown_fields(metadata, STATISTICAL_METADATA_FIELDS, "statistical_metadata")
    required = {
        "schema_version",
        "test_type",
        "permutation_count",
        "correction_method",
        "alpha",
        "effect_size_type",
        "clustering_unit",
        "confirmatory",
    }
    missing = sorted(required - set(metadata))
    if missing:
        raise ValueError(f"statistical_metadata is missing required fields: {missing}")
    if metadata["schema_version"] != STATISTICAL_METADATA_SCHEMA_VERSION:
        raise ValueError(f"unsupported statistical metadata schema: {metadata['schema_version']!r}")
    test_type = require_string(metadata, "test_type")
    correction_method = require_string(metadata, "correction_method")
    clustering_unit = require_string(metadata, "clustering_unit")
    effect_size_type = require_string(metadata, "effect_size_type")
    permutation_count = require_int(metadata, "permutation_count")
    alpha = metadata.get("alpha")
    confirmatory = metadata.get("confirmatory")
    if correction_method not in CORRECTION_METHODS:
        raise ValueError(f"unsupported correction_method: {correction_method!r}")
    if test_type not in PERMUTATION_TEST_TYPES:
        raise ValueError(f"unsupported test_type: {test_type!r}")
    if not effect_size_type:
        raise ValueError("effect_size_type must be non-empty")
    if not isinstance(alpha, int | float) or not 0 < float(alpha) <= 0.1:
        raise ValueError("alpha must be in (0, 0.1]")
    if not isinstance(confirmatory, bool):
        raise ValueError("confirmatory must be boolean")
    if permutation_count < 0:
        raise ValueError("permutation_count must be non-negative")
    if confirmatory and clustering_unit.lower() in PROMPT_LEVEL_CLUSTERING_UNITS:
        raise ValueError("confirmatory inference may not use prompt-level clustering")
    if confirmatory and test_type in PERMUTATION_TEST_TYPES and permutation_count < 1000:
        raise ValueError("confirmatory permutation tests require at least 1000 permutations")


def validate_cluster_manifest(manifest: dict[str, Any], *, require_stable_id: bool = True) -> None:
    reject_sensitive_fields(manifest)
    reject_unknown_fields(manifest, CLUSTER_MANIFEST_FIELDS, "cluster manifest")
    required = {
        "schema_version",
        "cluster_id",
        "concept_family",
        "exemplar",
        "template_id",
        "seed",
        "split_role",
        "prompt_ids",
        "model_id",
        "frame_id",
        "clustering_unit",
        "evidence_class",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise ValueError(f"cluster manifest is missing required fields: {missing}")
    if manifest["schema_version"] != CLUSTER_SCHEMA_VERSION:
        raise ValueError(f"unsupported cluster manifest schema: {manifest['schema_version']!r}")
    require_string(manifest, "cluster_id")
    require_string(manifest, "concept_family")
    require_string(manifest, "exemplar")
    require_string(manifest, "template_id")
    require_int(manifest, "seed")
    split_role = require_string(manifest, "split_role")
    model_id = require_string(manifest, "model_id")
    require_string(manifest, "frame_id")
    clustering_unit = require_string(manifest, "clustering_unit")
    evidence_class = require_string(manifest, "evidence_class")
    if split_role not in SPLIT_ROLES:
        raise ValueError(f"unsupported split_role: {split_role!r}")
    if not model_id:
        raise ValueError("model_id must be non-empty")
    if clustering_unit.lower() in PROMPT_LEVEL_CLUSTERING_UNITS:
        raise ValueError("cluster manifests may not declare prompt-level clustering")
    if evidence_class not in EVIDENCE_CLASSES:
        raise ValueError(f"unsupported evidence_class: {evidence_class!r}")
    validate_prompt_ids(manifest["prompt_ids"])
    validate_artifacts(manifest.get("artifacts"))
    metadata = manifest.get("statistical_metadata")
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError("statistical_metadata must be an object when present")
        validate_statistical_metadata(metadata)
    if require_stable_id:
        expected = stable_cluster_id(manifest)
        if manifest["cluster_id"] != expected:
            raise ValueError(f"cluster_id is not stable for manifest semantics: expected {expected}")


def validate_cluster_manifest_path(path: Path, *, require_stable_id: bool = True) -> dict[str, Any]:
    manifest = load_json(path)
    validate_cluster_manifest(manifest, require_stable_id=require_stable_id)
    return {
        "path": str(path),
        "schema_version": manifest["schema_version"],
        "cluster_id": manifest["cluster_id"],
        "split_role": manifest["split_role"],
        "clustering_unit": manifest["clustering_unit"],
        "prompt_count": len(manifest["prompt_ids"]),
        "valid": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate SNO cluster manifest JSON files.")
    parser.add_argument("paths", nargs="+", help="Cluster manifest JSON files to validate.")
    parser.add_argument("--no-stable-id-check", action="store_true", help="Skip stable cluster_id derivation check.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    reports = [
        validate_cluster_manifest_path(Path(path), require_stable_id=not args.no_stable_id_check) for path in args.paths
    ]
    print(json.dumps({"schema_version": "sno.cluster_manifest_validation.v0", "valid": True, "manifests": reports}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
