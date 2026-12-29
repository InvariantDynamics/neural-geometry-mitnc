from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_extractor_contract import (
    ACTIVATION_EXTRACTOR_CONTRACT_CLAIM_CLASSIFICATION,
    ACTIVATION_EXTRACTOR_CONTRACT_SCHEMA_VERSION,
    REQUIRED_FEATURE_FAMILIES,
    validate_activation_extractor_contract,
)
from neural_geometry.signature_fidelity_activation_manifest import validate_activation_dataset_manifest
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, pairwise_distance_matrix, sha256_file, utc_timestamp


ACTIVATION_EXTRACTION_REPORT_SCHEMA_VERSION = "sno.signature_fidelity_activation_extraction_report.v0"
ACTIVATION_EXTRACTION_REPORT_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_EXTRACTION_REPORT"
ACTIVATION_EXTRACTION_REPORT_CLAIM_CLASSIFICATION = "activation_extraction_metadata_report_not_benchmark_claim"
ACTIVATION_EXTRACTION_REPORT_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_extraction_report_validation.v0"
ACTIVATION_EXTRACTION_REPORT_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_EXTRACTION_REPORT_VALIDATION"
ACTIVATION_EXTRACTION_REPORT_VALIDATION_CLAIM_CLASSIFICATION = "activation_extraction_metadata_report_validation_not_benchmark_claim"
ACTIVATION_EXTRACTION_REPORT_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_activation_extraction_report_package.v0"
ACTIVATION_EXTRACTION_REPORT_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_EXTRACTION_REPORT_PACKAGE"
ACTIVATION_EXTRACTION_REPORT_PACKAGE_CLAIM_CLASSIFICATION = "activation_extraction_metadata_report_package_not_benchmark_claim"
ACTIVATION_EXTRACTION_REPORT_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_extraction_report_package_validation.v0"
ACTIVATION_EXTRACTION_REPORT_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_EXTRACTION_REPORT_PACKAGE_VALIDATION"
ACTIVATION_EXTRACTION_REPORT_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "activation_extraction_metadata_report_package_validation_not_benchmark_claim"


def stable_report_id(*parts: str | None) -> str:
    encoded = "|".join(part or "" for part in parts).encode("utf-8")
    return f"signature_fidelity_activation_extraction_report_{hashlib.sha256(encoded).hexdigest()[:16]}"


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_behavior_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if line.strip():
            payload = json.loads(line)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def tensor_key_parts(tensor_key: str) -> tuple[str, int, str]:
    if "__layer_" not in tensor_key:
        return tensor_key, -1, "unknown_state_summary"
    prompt_set_key, rest = tensor_key.split("__layer_", 1)
    if "__" not in rest:
        return prompt_set_key, -1, "unknown_state_summary"
    layer_text, role = rest.split("__", 1)
    try:
        layer_index = int(layer_text)
    except ValueError:
        layer_index = -1
    if role == "source_final_token":
        role_label = "source_state_summary"
    elif role == "distance_unit_final_token":
        role_label = "distance_unit_state_summary"
    else:
        role_label = "unknown_state_summary"
    return prompt_set_key, layer_index, role_label


def numeric_summary(values: torch.Tensor) -> dict[str, float | int | None]:
    flat = values.detach().float().cpu().flatten()
    if flat.numel() == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": int(flat.numel()),
        "mean": round(float(flat.mean().item()), 10),
        "std": round(float(flat.std(unbiased=False).item()), 10),
        "min": round(float(flat.min().item()), 10),
        "max": round(float(flat.max().item()), 10),
    }


def vector_matrix(tensor: torch.Tensor) -> torch.Tensor:
    values = tensor.detach().float().cpu()
    if values.ndim == 0:
        return values.reshape(1, 1)
    if values.ndim == 1:
        return values.reshape(1, values.shape[0])
    if values.ndim == 2:
        return values
    return values.flatten(start_dim=1)


def pairwise_summary(vectors: torch.Tensor) -> dict[str, Any]:
    if vectors.shape[0] < 2:
        return {
            "pair_count": 0,
            "cosine_distance_summary": numeric_summary(torch.tensor([], dtype=torch.float32)),
            "euclidean_distance_summary": numeric_summary(torch.tensor([], dtype=torch.float32)),
        }
    pair_indices = torch.triu_indices(vectors.shape[0], vectors.shape[0], offset=1)
    cosine = pairwise_distance_matrix(vectors, "cosine_distance")[pair_indices[0], pair_indices[1]]
    euclidean = pairwise_distance_matrix(vectors, "euclidean_distance")[pair_indices[0], pair_indices[1]]
    return {
        "pair_count": int(cosine.numel()),
        "cosine_distance_summary": numeric_summary(cosine),
        "euclidean_distance_summary": numeric_summary(euclidean),
    }


def metric_summary_for_layer(metric_bundle: dict[str, Any], prompt_set_key: str, layer_index: int) -> dict[str, Any]:
    summaries = metric_bundle.get("distance_summaries_by_prompt_set") if isinstance(metric_bundle.get("distance_summaries_by_prompt_set"), dict) else {}
    for item in summaries.get(prompt_set_key, []) if isinstance(summaries.get(prompt_set_key), list) else []:
        if not isinstance(item, dict) or item.get("layer_index") != layer_index:
            continue
        return {
            "state_shape": item.get("state_shape"),
            "source_state_shape": item.get("source_state_shape"),
            "source_prompt_count": item.get("source_prompt_count"),
            "distance_unit_count": item.get("distance_unit_count"),
            "pair_count": item.get("pair_count"),
            "structure_neighbor_pair_count": item.get("structure_neighbor_pair_count"),
            "non_neighbor_pair_count": item.get("non_neighbor_pair_count"),
            "cosine_neighbor_mean": item.get("structure_neighbor_cosine_distance_mean"),
            "cosine_non_neighbor_mean": item.get("non_neighbor_cosine_distance_mean"),
            "euclidean_neighbor_mean": item.get("structure_neighbor_euclidean_distance_mean"),
            "euclidean_non_neighbor_mean": item.get("non_neighbor_euclidean_distance_mean"),
        }
    return {}


def behavior_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_prompt_set: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_prompt_set.setdefault(str(row.get("prompt_set_id", "unknown")), []).append(row)
    summaries: dict[str, dict[str, Any]] = {}
    for prompt_set_id, prompt_rows in sorted(by_prompt_set.items()):
        first_choice_probabilities: list[float] = []
        choice_payload_row_count = 0
        text_persisted_false_count = 0
        for row in prompt_rows:
            choices = row.get("top_tokens")
            if isinstance(choices, list) and choices:
                choice_payload_row_count += 1
                first = choices[0]
                if isinstance(first, dict) and isinstance(first.get("probability"), int | float):
                    first_choice_probabilities.append(float(first["probability"]))
            if row.get("prompt_text_persisted") is False:
                text_persisted_false_count += 1
        summaries[prompt_set_id] = {
            "row_count": len(prompt_rows),
            "choice_payload_row_count": choice_payload_row_count,
            "text_persisted_false_count": text_persisted_false_count,
            "first_choice_probability_summary": numeric_summary(torch.tensor(first_choice_probabilities, dtype=torch.float32)),
        }
    return {
        "row_count": len(rows),
        "prompt_set_count": len(summaries),
        "by_prompt_set": summaries,
    }


def metric_bundle_summary(metric_bundle: dict[str, Any]) -> dict[str, Any]:
    summaries = metric_bundle.get("distance_summaries_by_prompt_set") if isinstance(metric_bundle.get("distance_summaries_by_prompt_set"), dict) else {}
    layer_summary_count = sum(len(value) for value in summaries.values() if isinstance(value, list))
    return {
        "schema_version": metric_bundle.get("schema_version"),
        "metric_family_count": len(metric_bundle.get("metric_families", [])) if isinstance(metric_bundle.get("metric_families"), list) else 0,
        "distance_summary_prompt_set_count": len(summaries),
        "distance_summary_layer_count": layer_summary_count,
    }


def tensor_summary_row(
    *,
    tensor_key: str,
    tensor: torch.Tensor,
    contract: dict[str, Any],
    metric_bundle: dict[str, Any],
) -> dict[str, Any]:
    prompt_set_key, layer_index, role_label = tensor_key_parts(tensor_key)
    vectors = vector_matrix(tensor)
    norms = torch.linalg.vector_norm(vectors, dim=-1)
    centered = vectors - vectors.mean(dim=0, keepdim=True)
    source = contract.get("source_manifests") if isinstance(contract.get("source_manifests"), dict) else {}
    source_refs = {
        "benchmark_id": source.get("benchmark_id"),
        "run_manifest_id": source.get("run_manifest_id"),
        "split_manifest_id": source.get("split_manifest_id"),
        "split_role": source.get("split_role"),
        "model_key": source.get("model_ref", {}).get("model_key") if isinstance(source.get("model_ref"), dict) else None,
    }
    row_identity = {
        **source_refs,
        "contract_id": contract.get("contract_id"),
        "prompt_set_key": prompt_set_key,
        "layer_index": layer_index,
        "unit_scope": role_label,
    }
    return {
        "row_id": f"activation_summary_{stable_hash(row_identity)[:16]}",
        "row_provenance_hash": stable_hash(row_identity),
        "source_refs": source_refs,
        "tensor_prompt_set_key": prompt_set_key,
        "layer_index": layer_index,
        "unit_scope": role_label,
        "state_shape": list(tensor.shape),
        "unit_count": int(vectors.shape[0]),
        "coordinate_dimension": int(vectors.shape[1]),
        "feature_family_values": {
            "activation_norm_summary": numeric_summary(norms),
            "activation_centering_summary": {
                "centroid_norm": round(float(torch.linalg.vector_norm(vectors.mean(dim=0)).item()), 10),
                "mean_abs_centered_coordinate": round(float(centered.abs().mean().item()), 10),
            },
            "pairwise_distance_summary": pairwise_summary(vectors),
            "neighborhood_preservation_summary": metric_summary_for_layer(metric_bundle, prompt_set_key, layer_index),
            "declared_edge_distance_summary": metric_summary_for_layer(metric_bundle, prompt_set_key, layer_index),
        },
    }


def build_activation_extraction_report(
    *,
    contract: dict[str, Any],
    activation_dataset_manifest: dict[str, Any],
    state_tensors: dict[str, torch.Tensor],
    behavior_rows: list[dict[str, Any]],
    metric_bundle: dict[str, Any],
    state_tensor_payload_sha256: str,
    behavior_payload_sha256: str,
    metric_bundle_payload_sha256: str,
) -> dict[str, Any]:
    summary_rows = [
        tensor_summary_row(tensor_key=tensor_key, tensor=tensor, contract=contract, metric_bundle=metric_bundle)
        for tensor_key, tensor in sorted(state_tensors.items())
    ]
    return {
        "schema_version": ACTIVATION_EXTRACTION_REPORT_SCHEMA_VERSION,
        "report_id": stable_report_id(
            contract.get("contract_id"),
            activation_dataset_manifest.get("manifest_id"),
            state_tensor_payload_sha256,
            behavior_payload_sha256,
            metric_bundle_payload_sha256,
        ),
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_EXTRACTION_REPORT_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_EXTRACTION_REPORT_CLAIM_CLASSIFICATION,
        "source_contract_id": contract.get("contract_id"),
        "source_contract_schema_version": contract.get("schema_version"),
        "source_contract_claim_classification": contract.get("claim_classification"),
        "source_activation_dataset_manifest_id": activation_dataset_manifest.get("manifest_id"),
        "payload_boundary": {
            "explicit_payload_command_used": True,
            "input_paths_rendered": False,
            "raw_tensor_values_rendered": False,
            "behavior_tokens_rendered": False,
            "metric_distance_matrices_rendered": False,
            "raw_feature_vectors_rendered": False,
            "output_written_outside_repo_required": True,
        },
        "payload_artifact_hashes": {
            "state_tensor_payload_sha256": state_tensor_payload_sha256,
            "behavior_payload_sha256": behavior_payload_sha256,
            "metric_bundle_payload_sha256": metric_bundle_payload_sha256,
        },
        "feature_families": sorted(REQUIRED_FEATURE_FAMILIES),
        "summary_row_count": len(summary_rows),
        "summary_rows": summary_rows,
        "behavior_hit_rate_summary": behavior_summary(behavior_rows),
        "metric_bundle_gate_summary": metric_bundle_summary(metric_bundle),
        "decision_boundary": {
            "status": "payload_read_metadata_safe_summary_only",
            "claim_boundary": "reads local payload files only under explicit command and emits aggregate summaries only; does not render raw tensors, behavior choices, prompts, matrices, or feature vectors and does not validate SNO or surrogate quality",
        },
        "limitations": [
            "activation extraction metadata report; not benchmark evidence by itself",
            "aggregate summaries are observer-frame diagnostics, not latent geometry ground truth",
            "does not render raw prompts, logits, hidden states, tensor values, behavior choices, distance matrices, metric arrays, model outputs, or model weights",
            "does not train or evaluate a surrogate observer and does not validate SNO, topology recovery, H1, H2, steering, or production readiness",
        ],
    }


def validate_activation_extraction_report(
    report: dict[str, Any],
    *,
    contract: dict[str, Any] | None = None,
    activation_dataset_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ACTIVATION_EXTRACTION_REPORT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ACTIVATION_EXTRACTION_REPORT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ACTIVATION_EXTRACTION_REPORT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if report.get("source_contract_schema_version") != ACTIVATION_EXTRACTOR_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_source_contract_schema_version")
    if report.get("source_contract_claim_classification") != ACTIVATION_EXTRACTOR_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_contract_claim_classification")
    if contract is not None:
        contract_validation = validate_activation_extractor_contract(contract, activation_dataset_manifest=activation_dataset_manifest)
        if contract_validation.get("valid") is not True:
            errors.append("source_contract_invalid")
        if report.get("source_contract_id") != contract.get("contract_id"):
            errors.append("source_contract_id_mismatch")
    if activation_dataset_manifest is not None:
        manifest_validation = validate_activation_dataset_manifest(activation_dataset_manifest)
        if manifest_validation.get("valid") is not True:
            errors.append("source_activation_dataset_manifest_invalid")
        if report.get("source_activation_dataset_manifest_id") != activation_dataset_manifest.get("manifest_id"):
            errors.append("source_activation_dataset_manifest_id_mismatch")
    boundary = report.get("payload_boundary") if isinstance(report.get("payload_boundary"), dict) else {}
    for field in [
        "input_paths_rendered",
        "raw_tensor_values_rendered",
        "behavior_tokens_rendered",
        "metric_distance_matrices_rendered",
        "raw_feature_vectors_rendered",
    ]:
        if boundary.get(field) is not False:
            errors.append(f"{field}_must_be_false")
    if boundary.get("explicit_payload_command_used") is not True:
        errors.append("explicit_payload_command_required")
    rows = report.get("summary_rows") if isinstance(report.get("summary_rows"), list) else []
    if report.get("summary_row_count") != len(rows):
        errors.append("summary_row_count_mismatch")
    if not rows:
        errors.append("missing_summary_rows")
    feature_families = set(report.get("feature_families", [])) if isinstance(report.get("feature_families"), list) else set()
    if REQUIRED_FEATURE_FAMILIES - feature_families:
        errors.append("missing_feature_family_coverage")
    hashes = report.get("payload_artifact_hashes") if isinstance(report.get("payload_artifact_hashes"), dict) else {}
    for field in ["state_tensor_payload_sha256", "behavior_payload_sha256", "metric_bundle_payload_sha256"]:
        value = hashes.get(field)
        if not isinstance(value, str) or len(value) != 64:
            errors.append(f"invalid_{field}")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_EXTRACTION_REPORT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_EXTRACTION_REPORT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_EXTRACTION_REPORT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "report_id": report.get("report_id"),
        "source_contract_id": report.get("source_contract_id"),
        "summary_row_count": report.get("summary_row_count"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-safe activation extraction report shape, source continuity, and raw-payload exclusion only",
            "does not validate benchmark evidence, SNO, topology recovery, model behavior, or surrogate quality",
        ],
    }


def render_activation_extraction_report_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    hashes = report.get("payload_artifact_hashes") if isinstance(report.get("payload_artifact_hashes"), dict) else {}
    boundary = report.get("payload_boundary") if isinstance(report.get("payload_boundary"), dict) else {}
    lines = [
        "# Signature/Fidelity Activation Extraction Report Package",
        "",
        "## Claim Classification",
        "",
        f"- `{report.get('claim_classification')}`",
        "- package claim: `activation_extraction_metadata_report_package_not_benchmark_claim`",
        "",
        "## Evidence Class",
        "",
        f"- source report: `{report.get('evidence_class')}`",
        "- package: `SIGNATURE_FIDELITY_ACTIVATION_EXTRACTION_REPORT_PACKAGE`",
        "",
        "## Source Report",
        "",
        f"- Report ID: `{report.get('report_id')}`",
        f"- Source contract ID: `{report.get('source_contract_id')}`",
        f"- Source activation dataset manifest ID: `{report.get('source_activation_dataset_manifest_id')}`",
        f"- Summary row count: `{report.get('summary_row_count')}`",
        "",
        "## Validation",
        "",
        f"- Validation valid: `{str(validation.get('valid')).lower()}`",
        f"- Validation errors: `{', '.join(validation.get('errors', [])) if validation.get('errors') else 'none'}`",
        "",
        "## Feature Families",
        "",
    ]
    lines.extend(f"- `{family}`" for family in report.get("feature_families", []))
    lines.extend(
        [
            "",
            "## Payload Boundary",
            "",
            f"- Input paths rendered: `{str(boundary.get('input_paths_rendered')).lower()}`",
            f"- Raw tensor values rendered: `{str(boundary.get('raw_tensor_values_rendered')).lower()}`",
            f"- Behavior tokens rendered: `{str(boundary.get('behavior_tokens_rendered')).lower()}`",
            f"- Metric distance matrices rendered: `{str(boundary.get('metric_distance_matrices_rendered')).lower()}`",
            f"- Raw feature vectors rendered: `{str(boundary.get('raw_feature_vectors_rendered')).lower()}`",
            "- Raw payload content packaged: `false`",
            "",
            "## Artifact Hash Presence",
            "",
        ]
    )
    for key in ["state_tensor_payload_sha256", "behavior_payload_sha256", "metric_bundle_payload_sha256"]:
        value = hashes.get(key)
        lines.append(f"- `{key}` present: `{str(isinstance(value, str) and len(value) == 64).lower()}`")
    lines.extend(
        [
            "",
            "## Non-Claims",
            "",
            "- This package is not benchmark evidence.",
            "- This package does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness.",
            "- Aggregate activation summaries are observer-frame diagnostics, not latent geometry ground truth.",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {limitation}" for limitation in report.get("limitations", []))
    lines.append("")
    return "\n".join(lines)


def activation_extraction_report_package_manifest(
    report: dict[str, Any], validation: dict[str, Any], files: dict[str, Path]
) -> dict[str, Any]:
    return {
        "schema_version": ACTIVATION_EXTRACTION_REPORT_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_EXTRACTION_REPORT_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_EXTRACTION_REPORT_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_id": report.get("report_id"),
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "source_contract_id": report.get("source_contract_id"),
        "source_activation_dataset_manifest_id": report.get("source_activation_dataset_manifest_id"),
        "validation_valid": bool(validation.get("valid")),
        "raw_payload_content_packaged": False,
        "files": {name: {"path": path.name, "sha256": file_sha256(path)} for name, path in sorted(files.items())},
        "limitations": [
            "metadata-only activation extraction report package; not benchmark evidence",
            "does not package raw prompts, logits, hidden states, tensor values, behavior choices, distance matrices, metric arrays, model outputs, model weights, or W&B internals",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def write_activation_extraction_report_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_activation_extraction_report(report)
    report_path = output_dir / "report.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "report.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_activation_extraction_report_markdown(report, validation))
    manifest = activation_extraction_report_package_manifest(
        report,
        validation,
        {"report": report_path, "summary": summary_path, "validation": validation_path},
    )
    write_json(manifest_path, manifest)
    return {
        "report": str(report_path),
        "summary": str(summary_path),
        "validation": str(validation_path),
        "manifest": str(manifest_path),
    }


def load_activation_extraction_report_package(report_dir: Path) -> tuple[dict[str, Any], str, dict[str, Any], dict[str, Any]]:
    report_path = report_dir / "report.json"
    summary_path = report_dir / "report.md"
    validation_path = report_dir / "validation.json"
    manifest_path = report_dir / "manifest.json"
    for path in [report_path, summary_path, validation_path, manifest_path]:
        if not path.exists():
            raise ValueError(f"missing {path.name} in {report_dir}")
    return load_json(report_path), summary_path.read_text(), load_json(validation_path), load_json(manifest_path)


def validate_activation_extraction_report_package(report_dir: Path) -> dict[str, Any]:
    report, markdown, validation, manifest = load_activation_extraction_report_package(report_dir)
    errors: list[str] = []
    report_validation = validate_activation_extraction_report(report)
    if report_validation.get("valid") is not True:
        errors.append("source_report_invalid")
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if manifest.get("schema_version") != ACTIVATION_EXTRACTION_REPORT_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    if manifest.get("evidence_class") != ACTIVATION_EXTRACTION_REPORT_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_manifest_evidence_class")
    if manifest.get("claim_classification") != ACTIVATION_EXTRACTION_REPORT_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_manifest_claim_classification")
    if manifest.get("validation_valid") is not True:
        errors.append("manifest_validation_not_valid")
    if manifest.get("raw_payload_content_packaged") is not False:
        errors.append("raw_payload_content_packaged_must_be_false")
    expected_files = {
        "report": report_dir / "report.json",
        "summary": report_dir / "report.md",
        "validation": report_dir / "validation.json",
    }
    manifest_files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    for name, path in expected_files.items():
        raw_entry = manifest_files.get(name)
        entry = raw_entry if isinstance(raw_entry, dict) else {}
        if entry.get("path") != path.name:
            errors.append(f"invalid_manifest_path_{name}")
        if entry.get("sha256") != file_sha256(path):
            errors.append(f"invalid_manifest_sha256_{name}")
    required_sections = [
        "# Signature/Fidelity Activation Extraction Report Package",
        "## Claim Classification",
        "## Evidence Class",
        "## Source Report",
        "## Validation",
        "## Feature Families",
        "## Payload Boundary",
        "## Artifact Hash Presence",
        "## Non-Claims",
        "## Limitations",
    ]
    if any(section not in markdown for section in required_sections):
        errors.append("missing_required_markdown_sections")
    required_markdown_markers = [
        "Raw payload content packaged: `false`",
        "Source contract ID:",
        "Source activation dataset manifest ID:",
        "Summary row count:",
        "not benchmark evidence",
        "does not validate SNO",
        "production readiness",
    ]
    if any(marker not in markdown for marker in required_markdown_markers):
        errors.append("missing_required_markdown_claim_boundary")
    required_limitations = ["metadata-only", "not benchmark evidence", "does not package raw", "does not validate SNO"]
    combined_limitations = "\n".join(str(item) for item in manifest.get("limitations", [])).lower()
    if any(text.lower() not in combined_limitations for text in required_limitations):
        errors.append("missing_required_manifest_limitations")
    combined = (
        f"{json.dumps(report, sort_keys=True).lower()}\n"
        f"{json.dumps(validation, sort_keys=True).lower()}\n"
        f"{json.dumps(manifest, sort_keys=True).lower()}\n"
        f"{markdown.lower()}"
    )
    prohibited_keys = walk_for_prohibited_keys({"report": report, "validation": validation, "manifest": manifest})
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_EXTRACTION_REPORT_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_EXTRACTION_REPORT_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_EXTRACTION_REPORT_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "report_id": report.get("report_id"),
        "summary_row_count": report.get("summary_row_count"),
        "validation_valid": validation.get("valid"),
        "raw_payload_content_packaged": manifest.get("raw_payload_content_packaged"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates package completeness, source report validation continuity, manifest hashes, and raw-payload exclusion only",
            "does not validate benchmark evidence, SNO, topology recovery, model behavior, or surrogate quality",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-safe activation extraction report from outside-Git payloads.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--activation-dataset-manifest", required=True, type=Path)
    parser.add_argument("--state-tensor-payload", required=True, type=Path)
    parser.add_argument("--behavior-payload", required=True, type=Path)
    parser.add_argument("--metric-bundle-payload", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    state_tensor_payload = Path(args.state_tensor_payload).resolve()
    behavior_payload = Path(args.behavior_payload).resolve()
    metric_bundle_payload = Path(args.metric_bundle_payload).resolve()
    for path in [output, state_tensor_payload, behavior_payload, metric_bundle_payload]:
        assert_path_outside_repo(path, repo_root)
    contract = load_json(Path(args.contract).resolve())
    activation_dataset_manifest = load_json(Path(args.activation_dataset_manifest).resolve())
    report = build_activation_extraction_report(
        contract=contract,
        activation_dataset_manifest=activation_dataset_manifest,
        state_tensors=load_file(state_tensor_payload),
        behavior_rows=load_behavior_rows(behavior_payload),
        metric_bundle=load_json(metric_bundle_payload),
        state_tensor_payload_sha256=sha256_file(state_tensor_payload),
        behavior_payload_sha256=sha256_file(behavior_payload),
        metric_bundle_payload_sha256=sha256_file(metric_bundle_payload),
    )
    write_json(output, report)
    validation = validate_activation_extraction_report(report, contract=contract, activation_dataset_manifest=activation_dataset_manifest)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-safe activation extraction report.")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--activation-dataset-manifest", type=Path)
    args = parser.parse_args(argv)
    contract = load_json(Path(args.contract).resolve()) if args.contract else None
    activation_dataset_manifest = load_json(Path(args.activation_dataset_manifest).resolve()) if args.activation_dataset_manifest else None
    validation = validate_activation_extraction_report(
        load_json(Path(args.report).resolve()),
        contract=contract,
        activation_dataset_manifest=activation_dataset_manifest,
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-safe activation extraction report package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    report = load_json(Path(args.report).resolve())
    paths = write_activation_extraction_report_package(report, output_dir)
    validation = validate_activation_extraction_report_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-safe activation extraction report package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_activation_extraction_report_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
