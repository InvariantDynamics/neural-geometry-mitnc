from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.model_registry import DEFAULT_REGISTRY_ID, load_model_registry
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_scan import write_json
from neural_geometry.tomographic_zoom_targets import ZOOM_TARGETS_SCHEMA_VERSION


FEATURE_DATASET_SCHEMA_VERSION = "sno.tomographic_feature_dataset.v0"
FEATURE_DATASET_EVIDENCE_CLASS = "DIAGNOSTIC_TOMOGRAPHIC_FEATURE_DATASET"
FEATURE_DATASET_CLAIM_CLASSIFICATION = "tomographic_feature_dataset_not_model_evidence"

PROHIBITED_FEATURE_MARKERS = [
    "prompt_text",
    "cosine_distance_matrix",
    "euclidean_distance_matrix",
    ".safetensors",
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _row_id(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()[:24]


def _scan_id_from_root(scan_root: Path) -> str:
    name = scan_root.name.lower()
    if "tinyllama" in name:
        return "tinyllama_z2_regional_tomology_v0" if "z2" in name or "regional" in name else "tinyllama_z1_tomographic_scan_v0"
    if "z2" in name or "regional" in name:
        return "pythia_family_z2_regional_tomology_v0"
    return "pythia_family_baseline_tomographic_scan_v0"


def _resolution_from_scan_id(scan_id: str) -> str:
    return "Z2_REGIONAL_TOMOLOGY" if "z2" in scan_id.lower() else "Z1_COARSE_MORPHOLOGY"


def _control_panel(prompt_set_id: str) -> str:
    if prompt_set_id.endswith("_v0"):
        return prompt_set_id.removesuffix("_v0") + "_shuffled_labels_v0"
    return f"{prompt_set_id}_shuffled_labels_v0"


def _zoom_membership(zoom_targets: dict[str, Any] | list[dict[str, Any]] | None) -> tuple[dict[str, list[str]], dict[str, str]]:
    memberships: dict[str, list[str]] = {}
    priorities: dict[str, str] = {}
    if not zoom_targets:
        return memberships, priorities
    if isinstance(zoom_targets, list):
        for item in zoom_targets:
            item_memberships, item_priorities = _zoom_membership(item)
            for panel_id, target_ids in item_memberships.items():
                memberships.setdefault(panel_id, []).extend(target_ids)
            for panel_id, priority in item_priorities.items():
                current = priorities.get(panel_id)
                rank = {"high": 0, "medium": 1, "low": 2}
                if current is None or rank.get(priority, 99) < rank.get(current, 99):
                    priorities[panel_id] = priority
        return {key: sorted(set(value)) for key, value in memberships.items()}, priorities
    if zoom_targets.get("schema_version") != ZOOM_TARGETS_SCHEMA_VERSION:
        raise ValueError("unsupported zoom targets schema")
    rank = {"high": 0, "medium": 1, "low": 2}
    for target in zoom_targets.get("targets", []):
        target_id = str(target.get("zoom_target_id"))
        priority = str(target.get("priority"))
        for panel in target.get("prompt_panels", []):
            panel_id = str(panel)
            memberships.setdefault(panel_id, []).append(target_id)
            current = priorities.get(panel_id)
            if current is None or rank.get(priority, 99) < rank.get(current, 99):
                priorities[panel_id] = priority
    return {key: sorted(value) for key, value in memberships.items()}, priorities


def _layer_lookup(payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(layer["layer_index"]): layer for layer in payload.get("layers", []) if isinstance(layer, dict) and isinstance(layer.get("layer_index"), int)}


def _metric_distance_features(distance_layer: dict[str, Any], metric: str) -> dict[str, Any]:
    if metric == "cosine_distance":
        neighbor = distance_layer.get("structure_neighbor_cosine_distance_mean")
        non_neighbor = distance_layer.get("non_neighbor_cosine_distance_mean")
    elif metric == "euclidean_distance":
        neighbor = distance_layer.get("structure_neighbor_euclidean_distance_mean")
        non_neighbor = distance_layer.get("non_neighbor_euclidean_distance_mean")
    else:
        neighbor = None
        non_neighbor = None
    margin = None
    ratio = None
    if isinstance(neighbor, int | float) and isinstance(non_neighbor, int | float):
        margin = float(non_neighbor) - float(neighbor)
        ratio = float(neighbor) / float(non_neighbor) if float(non_neighbor) != 0.0 else None
    return {
        "structure_neighbor_distance_mean": float(neighbor) if isinstance(neighbor, int | float) else None,
        "non_neighbor_distance_mean": float(non_neighbor) if isinstance(non_neighbor, int | float) else None,
        "neighbor_non_neighbor_margin": round(margin, 8) if margin is not None else None,
        "neighbor_non_neighbor_ratio": round(ratio, 8) if ratio is not None else None,
        "distance_unit_count": distance_layer.get("distance_unit_count"),
        "pair_count": distance_layer.get("pair_count"),
        "structure_neighbor_pair_count": distance_layer.get("structure_neighbor_pair_count"),
        "non_neighbor_pair_count": distance_layer.get("non_neighbor_pair_count"),
    }


def _activation_features(hidden_layer: dict[str, Any]) -> dict[str, Any]:
    return {
        "activation_mean": hidden_layer.get("mean"),
        "activation_std": hidden_layer.get("std"),
        "activation_min": hidden_layer.get("min"),
        "activation_max": hidden_layer.get("max"),
        "activation_l2_norm_mean": hidden_layer.get("l2_norm_mean"),
    }


def _read_run_rows(
    *,
    manifest_path: Path,
    scan_id: str,
    registry: dict[str, Any],
    zoom_memberships: dict[str, list[str]],
    zoom_priorities: dict[str, str],
) -> list[dict[str, Any]]:
    manifest = _load_json(manifest_path)
    artifact_paths = manifest.get("artifact_paths", {})
    structure_path = Path(artifact_paths.get("structure_recovery_report", ""))
    distance_path = Path(artifact_paths.get("distance_summary", ""))
    hidden_path = Path(artifact_paths.get("hidden_state_summary", ""))
    if not structure_path.exists() or not distance_path.exists() or not hidden_path.exists():
        return []
    structure = _load_json(structure_path)
    distance = _load_json(distance_path)
    hidden = _load_json(hidden_path)
    distance_by_layer = _layer_lookup(distance)
    hidden_by_layer = _layer_lookup(hidden)
    model_key = str(manifest.get("model_key"))
    prompt_set_id = str(manifest.get("prompt_set_id"))
    spec = registry.get(model_key)
    hidden_count = int(getattr(spec, "hidden_state_tensor_count", len(hidden_by_layer) or 1))
    final_layer = max(hidden_count - 1, 1)
    rows: list[dict[str, Any]] = []
    for structure_layer in structure.get("layers", []):
        layer_index = int(structure_layer["layer_index"])
        distance_layer = distance_by_layer.get(layer_index, {})
        hidden_layer = hidden_by_layer.get(layer_index, {})
        for metric_name, metric in structure_layer.get("metrics", {}).items():
            if metric_name not in {"cosine_distance", "euclidean_distance"} or not isinstance(metric, dict):
                continue
            rows.append(
                {
                    "row_id": _row_id(scan_id, model_key, prompt_set_id, layer_index, metric_name, manifest.get("run_id")),
                    "source_scan_id": scan_id,
                    "source_run_id": manifest.get("run_id"),
                    "resolution_level": _resolution_from_scan_id(scan_id),
                    "model_key": model_key,
                    "model_family": manifest.get("model_family"),
                    "model_scale_rank": None,
                    "hidden_state_tensor_count": hidden_count,
                    "prompt_set_id": prompt_set_id,
                    "panel_family": None,
                    "role": None,
                    "concept_family": manifest.get("concept_family"),
                    "ground_truth_topology": manifest.get("ground_truth_topology"),
                    "layer_index": layer_index,
                    "normalized_layer_depth": round(float(layer_index) / float(final_layer), 8),
                    "metric": metric_name,
                    "observed_spearman": metric.get("observed_spearman"),
                    "permutation_percentile": metric.get("permutation_percentile"),
                    "passed_exploratory_gate": bool(metric.get("passed_exploratory_gate")),
                    **_metric_distance_features(distance_layer, metric_name),
                    **_activation_features(hidden_layer),
                    "zoom_target_membership": zoom_memberships.get(prompt_set_id, []),
                    "zoom_priority": zoom_priorities.get(prompt_set_id, "none"),
                    "control_panel_id": _control_panel(prompt_set_id),
                    "paired_control_passed": None,
                    "raw_payload_content_rendered": False,
                }
            )
    return rows


def _enrich_rows(rows: list[dict[str, Any]]) -> None:
    pythia_order = ["pythia70m", "pythia160m", "pythia410m", "pythia1b", "pythia1_4b", "pythia2_8b", "pythia6_9b", "pythia12b"]
    scale_rank = {key: index for index, key in enumerate(pythia_order)}
    by_key = {(row["source_scan_id"], row["model_key"], row["prompt_set_id"], row["layer_index"], row["metric"]): row for row in rows}
    for row in rows:
        row["model_scale_rank"] = scale_rank.get(str(row["model_key"]))
        panel = str(row["prompt_set_id"])
        if "shuffled" in panel:
            row["role"] = "shuffled_control"
        elif "answered" in panel:
            row["role"] = "answer_visible_upper_bound"
        elif "choices" in panel:
            row["role"] = "answer_choice_operation_probe"
        elif "offset_addition" in panel:
            row["role"] = "operation_probe_positive"
        else:
            row["role"] = "known_geometry_positive"
        if "letter" in panel:
            row["panel_family"] = "line_order"
        elif "answered" in panel:
            row["panel_family"] = "answer_identity_geometry"
        elif "offset_addition" in panel or "choices" in panel:
            row["panel_family"] = "operation_result_geometry"
        else:
            row["panel_family"] = "lexical_cycle"
        control = by_key.get((row["source_scan_id"], row["model_key"], row["control_panel_id"], row["layer_index"], row["metric"]))
        row["paired_control_passed"] = control.get("passed_exploratory_gate") if control else None
        control_spearman = control.get("observed_spearman") if control else None
        if isinstance(control_spearman, int | float) and isinstance(row.get("observed_spearman"), int | float):
            row["positive_control_spearman_delta"] = round(float(row["observed_spearman"]) - float(control_spearman), 8)
        else:
            row["positive_control_spearman_delta"] = None


def build_feature_dataset(
    *,
    repo_root: Path,
    scan_roots: list[Path],
    zoom_targets: dict[str, Any] | list[dict[str, Any]] | None = None,
    registry_id: str = DEFAULT_REGISTRY_ID,
) -> dict[str, Any]:
    registry = load_model_registry(repo_root.resolve(), registry_id)
    zoom_memberships, zoom_priorities = _zoom_membership(zoom_targets)
    rows: list[dict[str, Any]] = []
    source_scan_roots: list[str] = []
    for scan_root in scan_roots:
        root = scan_root.expanduser().resolve()
        source_scan_roots.append(str(root))
        scan_id = _scan_id_from_root(root)
        for manifest_path in sorted(root.glob("*/manifest.json")):
            rows.extend(
                _read_run_rows(
                    manifest_path=manifest_path,
                    scan_id=scan_id,
                    registry=registry,
                    zoom_memberships=zoom_memberships,
                    zoom_priorities=zoom_priorities,
                )
            )
    _enrich_rows(rows)
    return {
        "schema_version": FEATURE_DATASET_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": FEATURE_DATASET_EVIDENCE_CLASS,
        "claim_classification": FEATURE_DATASET_CLAIM_CLASSIFICATION,
        "registry_id": registry_id,
        "source_scan_roots": source_scan_roots,
        "row_granularity": "model_prompt_layer_metric",
        "row_count": len(rows),
        "rows": rows,
        "feature_families": [
            "observer_metadata",
            "activation_summary_statistics",
            "distance_aggregate_summaries",
            "structure_recovery_metrics",
            "control_pair_deltas",
            "zoom_target_membership",
        ],
        "targets": ["passed_exploratory_gate", "observed_spearman", "permutation_percentile", "zoom_priority"],
        "leakage_notes": [
            "observed_spearman and permutation_percentile define the exploratory gate and must not be used as inputs when predicting pass/fail",
            "positive_control_spearman_delta includes target-adjacent information and should be reserved for residual diagnostics unless explicitly tested",
        ],
        "limitations": [
            "feature dataset is metadata and aggregate-summary only; no raw activations, logits, prompts, model outputs, or distance matrices are rendered",
            "aggregate features describe observer-frame diagnostics, not latent geometry truth",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_feature_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if dataset.get("schema_version") != FEATURE_DATASET_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if dataset.get("evidence_class") != FEATURE_DATASET_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if dataset.get("claim_classification") != FEATURE_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    rows = dataset.get("rows")
    if not isinstance(rows, list) or not rows:
        errors.append("missing_rows")
    else:
        seen: set[str] = set()
        for row in rows:
            row_id = row.get("row_id") if isinstance(row, dict) else None
            if not isinstance(row_id, str) or not row_id:
                errors.append("missing_row_id")
                continue
            if row_id in seen:
                errors.append("duplicate_row_id")
            seen.add(row_id)
            if row.get("raw_payload_content_rendered") is not False:
                errors.append("raw_payload_rendered")
    serialized = json.dumps(dataset, sort_keys=True).lower()
    for marker in PROHIBITED_FEATURE_MARKERS:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.tomographic_feature_dataset_validation.v0",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "row_count": len(rows) if isinstance(rows, list) else 0,
        "row_granularity": dataset.get("row_granularity"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build aggregate tomographic feature rows from smoke run artifacts.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--scan-root", action="append", required=True, type=Path)
    parser.add_argument("--zoom-targets", action="append", type=Path)
    parser.add_argument("--registry-id", default=DEFAULT_REGISTRY_ID)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    zoom_targets = [_load_json(path) for path in args.zoom_targets] if args.zoom_targets else None
    dataset = build_feature_dataset(repo_root=args.repo_root, scan_roots=args.scan_root, zoom_targets=zoom_targets, registry_id=args.registry_id)
    validation = validate_feature_dataset(dataset)
    if not validation["valid"]:
        raise ValueError(f"invalid tomographic feature dataset: {validation['errors']}")
    write_json(output, dataset)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate aggregate tomographic feature dataset.")
    parser.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_feature_dataset(_load_json(args.dataset)))
