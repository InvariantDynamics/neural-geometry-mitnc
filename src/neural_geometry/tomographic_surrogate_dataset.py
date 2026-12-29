from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.model_registry import DEFAULT_REGISTRY_ID, load_model_registry
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_scan import SCAN_READOUT_SCHEMA_VERSION, write_json
from neural_geometry.tomographic_zoom_targets import ZOOM_TARGETS_SCHEMA_VERSION


DATASET_SCHEMA_VERSION = "sno.tomographic_surrogate_dataset.v0"
DATASET_EVIDENCE_CLASS = "DIAGNOSTIC_SURROGATE_DATASET"
DATASET_CLAIM_CLASSIFICATION = "tomographic_surrogate_dataset_not_model_evidence"


def _row_id(*parts: str) -> str:
    text = "|".join(parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def _resolution_level(scan_id: str | None) -> str:
    if scan_id and "z2" in scan_id.lower():
        return "Z2_REGIONAL_TOMOLOGY"
    return "Z1_COARSE_MORPHOLOGY"


def _control_panel(prompt_set_id: str) -> str:
    if prompt_set_id.endswith("_v0"):
        return prompt_set_id.removesuffix("_v0") + "_shuffled_labels_v0"
    return prompt_set_id + "_shuffled_labels_v0"


def _zoom_membership(zoom_targets: dict[str, Any] | None) -> tuple[dict[str, list[str]], dict[str, str]]:
    memberships: dict[str, list[str]] = {}
    priorities: dict[str, str] = {}
    if not zoom_targets:
        return memberships, priorities
    if zoom_targets.get("schema_version") != ZOOM_TARGETS_SCHEMA_VERSION:
        raise ValueError("unsupported zoom-target schema")
    for target in zoom_targets.get("targets", []):
        target_id = str(target["zoom_target_id"])
        priority = str(target["priority"])
        for panel in target.get("prompt_panels", []):
            memberships.setdefault(str(panel), []).append(target_id)
            priorities[str(panel)] = min(priorities.get(str(panel), priority), priority, key={"high": 0, "medium": 1, "low": 2}.get)
    return memberships, priorities


def _metric(row: dict[str, Any]) -> dict[str, Any]:
    metric = row.get("best_metric") or {}
    return metric if isinstance(metric, dict) else {}


def build_surrogate_dataset(
    *,
    repo_root: Path,
    readouts: list[dict[str, Any]],
    zoom_targets: dict[str, Any] | None = None,
    registry_id: str = DEFAULT_REGISTRY_ID,
) -> dict[str, Any]:
    registry = load_model_registry(repo_root.resolve(), registry_id)
    model_order = [key for key in registry if key.startswith("pythia")]
    model_rank = {key: index for index, key in enumerate(model_order)}
    memberships, priorities = _zoom_membership(zoom_targets)
    rows: list[dict[str, Any]] = []
    source_scan_ids: list[str] = []
    for readout in readouts:
        if readout.get("schema_version") != SCAN_READOUT_SCHEMA_VERSION:
            raise ValueError("unsupported tomographic readout schema")
        scan_id = str(readout.get("scan_id") or "unknown_scan")
        source_scan_ids.append(scan_id)
        resolution = _resolution_level(scan_id)
        pass_by_model_panel = {
            (str(row["model_key"]), str(row["prompt_set_id"])): bool(row.get("exploratory_gate_passed"))
            for row in readout.get("rows", [])
        }
        for row in readout.get("rows", []):
            model_key = str(row["model_key"])
            prompt_set_id = str(row["prompt_set_id"])
            spec = registry.get(model_key)
            if spec is None:
                continue
            metric = _metric(row)
            layer_index = metric.get("layer_index")
            hidden_final = max(spec.hidden_state_tensor_count - 1, 1)
            normalized_layer_depth = float(layer_index) / hidden_final if isinstance(layer_index, int) else None
            control_passed = pass_by_model_panel.get((model_key, _control_panel(prompt_set_id)))
            observed_spearman = metric.get("observed_spearman")
            permutation_percentile = metric.get("permutation_percentile")
            rows.append(
                {
                    "row_id": _row_id(scan_id, model_key, prompt_set_id, str(layer_index), str(metric.get("metric"))),
                    "source_scan_id": scan_id,
                    "resolution_level": resolution,
                    "model_key": model_key,
                    "model_family": spec.family,
                    "model_scale_rank": model_rank.get(model_key),
                    "hidden_state_tensor_count": spec.hidden_state_tensor_count,
                    "best_layer_index": layer_index,
                    "normalized_layer_depth": round(normalized_layer_depth, 6) if normalized_layer_depth is not None else None,
                    "prompt_set_id": prompt_set_id,
                    "panel_family": row.get("panel_family"),
                    "role": row.get("role"),
                    "metric": metric.get("metric"),
                    "observed_spearman": float(observed_spearman) if isinstance(observed_spearman, int | float) else None,
                    "permutation_percentile": float(permutation_percentile) if isinstance(permutation_percentile, int | float) else None,
                    "passed_exploratory_gate": bool(row.get("exploratory_gate_passed")),
                    "paired_control_passed": control_passed,
                    "zoom_target_membership": sorted(memberships.get(prompt_set_id, [])),
                    "zoom_priority": priorities.get(prompt_set_id, "none"),
                }
            )
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": DATASET_EVIDENCE_CLASS,
        "claim_classification": DATASET_CLAIM_CLASSIFICATION,
        "registry_id": registry_id,
        "source_scan_ids": sorted(set(source_scan_ids)),
        "row_count": len(rows),
        "rows": rows,
        "targets": ["passed_exploratory_gate", "observed_spearman", "zoom_priority"],
        "feature_families": ["model_metadata", "layer_depth", "panel_metadata", "metric_metadata", "zoom_membership"],
        "limitations": [
            "surrogate dataset is metadata-only and diagnostic; it is not model evidence",
            "rows describe observer-frame scan outcomes, not latent geometry truth",
            "paired control fields can be predictive and must be treated as leakage-sensitive features",
            "does not validate MFKAN quality, SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_surrogate_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    if dataset.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise ValueError("unsupported tomographic surrogate dataset schema")
    if dataset.get("evidence_class") != DATASET_EVIDENCE_CLASS:
        raise ValueError("invalid surrogate dataset evidence_class")
    if dataset.get("claim_classification") != DATASET_CLAIM_CLASSIFICATION:
        raise ValueError("invalid surrogate dataset claim_classification")
    rows = dataset.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("surrogate dataset must contain rows")
    seen: set[str] = set()
    for row in rows:
        row_id = row.get("row_id")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("surrogate row missing row_id")
        if row_id in seen:
            raise ValueError(f"duplicate surrogate row_id: {row_id}")
        seen.add(row_id)
        if not isinstance(row.get("passed_exploratory_gate"), bool):
            raise ValueError(f"row {row_id} missing boolean passed_exploratory_gate")
        if row.get("zoom_priority") not in {"high", "medium", "low", "none"}:
            raise ValueError(f"row {row_id} has invalid zoom_priority")
    return {
        "schema_version": "sno.tomographic_surrogate_dataset_validation.v0",
        "valid": True,
        "row_count": len(rows),
        "source_scan_ids": dataset.get("source_scan_ids", []),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build metadata-only tomographic surrogate dataset rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--readout", action="append", required=True, type=Path)
    parser.add_argument("--zoom-targets", type=Path)
    parser.add_argument("--registry-id", default=DEFAULT_REGISTRY_ID)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    readouts = [json.loads(path.read_text()) for path in args.readout]
    zoom_targets = json.loads(args.zoom_targets.read_text()) if args.zoom_targets else None
    dataset = build_surrogate_dataset(
        repo_root=args.repo_root,
        readouts=readouts,
        zoom_targets=zoom_targets,
        registry_id=args.registry_id,
    )
    validation = validate_surrogate_dataset(dataset)
    write_json(output, dataset)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate metadata-only tomographic surrogate dataset rows.")
    parser.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_surrogate_dataset(json.loads(args.dataset.read_text())))
