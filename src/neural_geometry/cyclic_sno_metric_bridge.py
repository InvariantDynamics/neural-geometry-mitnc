from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo
from neural_geometry.sno_metric_adapter import build_model_facing_metric_adapter, validate_model_facing_metric_adapter

CYCLIC_SNO_BRIDGE_SCHEMA_VERSION = "sno.cyclic_sno_metric_bridge_source.v0"
CYCLIC_METRIC_BUNDLE_SCHEMA_VERSION = "sno.cyclic_benchmark_metric_bundle_payload.v0"
CYCLIC_METRIC_BUNDLE_MANIFEST_SCHEMA_VERSION = "sno.metric_bundle_manifest.v0"
BRIDGE_EPSILON = 1e-9


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def require_number(payload: dict[str, Any], key: str) -> float:
    value = payload.get(key)
    if not isinstance(value, int | float):
        raise ValueError(f"{key} must be numeric")
    return float(value)


def separation_quality(*, neighbor_mean: float, non_neighbor_mean: float) -> float:
    if neighbor_mean < 0.0 or non_neighbor_mean < 0.0:
        raise ValueError("distance means must be non-negative")
    margin = max(0.0, non_neighbor_mean - neighbor_mean)
    return margin / (non_neighbor_mean + BRIDGE_EPSILON)


def distance_error_proxy(*, neighbor_mean: float, non_neighbor_mean: float) -> float:
    if non_neighbor_mean <= 0.0:
        return 1.0
    return neighbor_mean / (non_neighbor_mean + BRIDGE_EPSILON)


def best_layer_summary(layer_summaries: list[dict[str, Any]], metric_prefix: str) -> dict[str, Any]:
    neighbor_key = f"structure_neighbor_{metric_prefix}_mean"
    non_neighbor_key = f"non_neighbor_{metric_prefix}_mean"

    def sort_key(summary: dict[str, Any]) -> tuple[float, float]:
        neighbor = require_number(summary, neighbor_key)
        non_neighbor = require_number(summary, non_neighbor_key)
        return (separation_quality(neighbor_mean=neighbor, non_neighbor_mean=non_neighbor), non_neighbor - neighbor)

    if not layer_summaries:
        raise ValueError("layer_summaries must be non-empty")
    return max(layer_summaries, key=sort_key)


def observer_frame_from_source(source: dict[str, Any], prompt_set_id: str, metric_prefix: str) -> dict[str, Any]:
    raw_frame_policy = source.get("frame_policy")
    raw_model_ref = source.get("model_ref")
    frame_policy: dict[str, Any] = raw_frame_policy if isinstance(raw_frame_policy, dict) else {}
    model_ref: dict[str, Any] = raw_model_ref if isinstance(raw_model_ref, dict) else {}
    system = model_ref.get("model_key") or model_ref.get("model_id") or "cyclic_model"
    token_position = frame_policy.get("token_position", "final_token")
    return {
        "system": str(system),
        "state": f"{token_position}_hidden_state_summary",
        "projection": f"cyclic_metric_bundle_prompt_set:{prompt_set_id}",
        "metric": metric_prefix,
        "density_measure": "prompt_set_distance_unit_summary",
        "intervention_family": "none",
    }


def metric_bundle_artifact_ref(*, source: dict[str, Any], manifest: dict[str, Any] | None) -> dict[str, Any]:
    if manifest is not None:
        if manifest.get("schema_version") != CYCLIC_METRIC_BUNDLE_MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"metric manifest schema_version must be {CYCLIC_METRIC_BUNDLE_MANIFEST_SCHEMA_VERSION}")
        return {
            "manifest_id": manifest.get("manifest_id"),
            "artifact_uri": manifest.get("artifact_uri"),
            "sha256": manifest.get("sha256"),
            "storage_class": manifest.get("storage_class"),
        }
    artifact_ref = source.get("metric_bundle_artifact_ref")
    if not isinstance(artifact_ref, dict):
        raise ValueError("metric_bundle_artifact_ref requires --metric-bundle-manifest or source.metric_bundle_artifact_ref")
    return artifact_ref


def source_ref_from_bridge_source(source: dict[str, Any], *, manifest: dict[str, Any] | None) -> dict[str, Any]:
    artifact_ref = metric_bundle_artifact_ref(source=source, manifest=manifest)
    manifest_payload = manifest or {}
    return {
        "source_report_id": source.get("source_report_id"),
        "source_schema_version": source.get("schema_version"),
        "metric_bundle_artifact_ref": artifact_ref,
        "model_ref": source.get("model_ref") or manifest_payload.get("model_ref"),
        "frame_policy": source.get("frame_policy") or manifest_payload.get("frame_policy"),
    }


def build_adapter_from_cyclic_bridge_source(
    source: dict[str, Any], *, prompt_set_id: str, metric_prefix: str = "cosine_distance", manifest: dict[str, Any] | None = None
) -> dict[str, Any]:
    if source.get("schema_version") not in {CYCLIC_SNO_BRIDGE_SCHEMA_VERSION, CYCLIC_METRIC_BUNDLE_SCHEMA_VERSION}:
        raise ValueError(
            f"source schema_version must be {CYCLIC_SNO_BRIDGE_SCHEMA_VERSION} or {CYCLIC_METRIC_BUNDLE_SCHEMA_VERSION}"
        )
    prohibited_keys = walk_for_prohibited_keys(source)
    combined_source = json.dumps(source, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined_source]
    if prohibited_keys or prohibited_substrings:
        raise ValueError(
            "cyclic bridge source contains prohibited raw payload keys or markers: "
            f"keys={prohibited_keys}; markers={prohibited_substrings}"
        )
    summaries_by_prompt_set = source.get("distance_summaries_by_prompt_set")
    if not isinstance(summaries_by_prompt_set, dict) or prompt_set_id not in summaries_by_prompt_set:
        raise ValueError("source must contain requested prompt_set_id in distance_summaries_by_prompt_set")
    raw_layer_summaries = summaries_by_prompt_set[prompt_set_id]
    if not isinstance(raw_layer_summaries, list) or not all(isinstance(item, dict) for item in raw_layer_summaries):
        raise ValueError("prompt-set layer summaries must be a list of objects")
    layer_summaries = [dict(item) for item in raw_layer_summaries]
    best = best_layer_summary(layer_summaries, metric_prefix)
    neighbor_key = f"structure_neighbor_{metric_prefix}_mean"
    non_neighbor_key = f"non_neighbor_{metric_prefix}_mean"
    neighbor_mean = require_number(best, neighbor_key)
    non_neighbor_mean = require_number(best, non_neighbor_key)
    error_proxy = distance_error_proxy(neighbor_mean=neighbor_mean, non_neighbor_mean=non_neighbor_mean)
    quality = separation_quality(neighbor_mean=neighbor_mean, non_neighbor_mean=non_neighbor_mean)
    distance_summary = {
        "projection_shadow_error": error_proxy,
        "scale_fit": 1.0,
        "max_projection_relative_error": error_proxy,
        "distance_correlation": quality,
        "local_geodesic_distortion": error_proxy,
        "source_prompt_set_id": prompt_set_id,
        "source_layer_index": best.get("layer_index"),
        "source_metric": metric_prefix,
        "source": "cyclic_metric_bundle_aggregate_distance_means",
    }
    topology_summary = {
        "preserved": quality > 0.0,
        "adapter": "cyclic_aggregate_neighbor_separation_proxy_v0",
        "separation_quality": quality,
    }
    return build_model_facing_metric_adapter(
        source=source_ref_from_bridge_source(source, manifest=manifest),
        observer_frame=observer_frame_from_source(source, prompt_set_id, metric_prefix),
        distance_summary={
            **distance_summary,
            "v0_degeneracy_warning": "v0_cyclic_bridge_assigns_same_error_proxy_to_PSE_and_LGD_and_uses_discontinuous_SO_topology_step",
        },
        topology_summary=topology_summary,
    )


def build_full_rank_formal_v1_target_vector(
    *,
    expected_distances: list[float],
    observed_distances: list[float],
    neighbor_mask: list[bool],
    scale_fit: float,
    local_radius: float,
) -> dict[str, float]:
    """Compute four genuinely distinct geometric observables for G4 v0.4 (no PSE==LGD duplication, no step jump)."""
    from neural_geometry.formal_metrics import (
        _spearman_correlation,
        formal_local_geodesic_distortion,
        formal_projection_shadow,
    )

    if len(expected_distances) != len(observed_distances) or len(expected_distances) != len(neighbor_mask):
        raise ValueError("expected_distances, observed_distances, and neighbor_mask must have equal length")
    neighbor_count = sum(1 for is_nb in neighbor_mask if is_nb)
    if neighbor_count == 0 or neighbor_count == len(neighbor_mask):
        raise ValueError("neighbor_mask must contain both neighbor and non-neighbor pairs")

    shadow = formal_projection_shadow(expected_distances, observed_distances, scale_fit=scale_fit)
    lgd = formal_local_geodesic_distortion(
        expected_distances,
        observed_distances,
        scale_fit=scale_fit,
        local_radius=local_radius,
    )
    spearman_fidelity = max(0.0, min(1.0, float(_spearman_correlation(expected_distances, observed_distances))))
    ranked_indices = sorted(range(len(observed_distances)), key=lambda idx: (observed_distances[idx], idx))
    top_k_hits = sum(1 for idx in ranked_indices[:neighbor_count] if neighbor_mask[idx])
    neighbor_edge_recall = top_k_hits / float(neighbor_count)
    return {
        "PSE_v1": float(shadow["pse"]),
        "Spearman_fidelity": spearman_fidelity,
        "LGD_v1": float(lgd["value"]),
        "neighbor_edge_recall": float(neighbor_edge_recall),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only SNO metric adapter from cyclic aggregate metric summaries.")
    _ = parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    _ = parser.add_argument("--cyclic-summary", required=True, type=Path)
    _ = parser.add_argument("--metric-bundle-manifest", type=Path)
    _ = parser.add_argument("--prompt-set-id", required=True)
    _ = parser.add_argument("--metric", default="cosine_distance", choices=["cosine_distance", "euclidean_distance"])
    _ = parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, Path(args.repo_root).resolve())
    manifest = None if args.metric_bundle_manifest is None else load_json(Path(args.metric_bundle_manifest).resolve())
    adapter = build_adapter_from_cyclic_bridge_source(
        load_json(Path(args.cyclic_summary).resolve()),
        prompt_set_id=args.prompt_set_id,
        metric_prefix=args.metric,
        manifest=manifest,
    )
    validation = validate_model_facing_metric_adapter(adapter)
    write_json(output, adapter)
    print(json.dumps({"adapter": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
