from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.cyclic_sno_metric_bridge import build_adapter_from_cyclic_bridge_source, load_json, write_json
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.sno_metric_adapter import validate_model_facing_metric_adapter

CYCLIC_SNO_ADAPTER_PACKAGE_SCHEMA_VERSION = "sno.cyclic_sno_metric_adapter_package.v0"
CYCLIC_SNO_ADAPTER_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.cyclic_sno_metric_adapter_package_validation.v0"
CYCLIC_SNO_ADAPTER_PACKAGE_CLAIM_CLASSIFICATION = "cyclic_sno_adapter_package_contract_only_not_sno_validity"


def safe_filename_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("._-") or "unnamed"


def adapter_filename(*, prompt_set_id: str, metric: str) -> str:
    return f"{safe_filename_component(prompt_set_id)}__{safe_filename_component(metric)}__sno_metric_adapter.json"


def build_adapter_package(
    *,
    metric_bundle: dict[str, Any],
    metric_bundle_manifest: dict[str, Any],
    prompt_set_ids: list[str],
    metrics: list[str],
    output_dir: Path,
) -> dict[str, Any]:
    if not prompt_set_ids:
        raise ValueError("at least one prompt set is required")
    if not metrics:
        raise ValueError("at least one metric is required")
    output_dir.mkdir(parents=True, exist_ok=True)
    adapters: list[dict[str, Any]] = []
    for prompt_set_id in prompt_set_ids:
        for metric in metrics:
            adapter = build_adapter_from_cyclic_bridge_source(
                metric_bundle,
                prompt_set_id=prompt_set_id,
                metric_prefix=metric,
                manifest=metric_bundle_manifest,
            )
            validation = validate_model_facing_metric_adapter(adapter)
            if validation["valid"] is not True:
                raise ValueError(f"adapter validation failed for {prompt_set_id}/{metric}: {validation['errors']}")
            filename = adapter_filename(prompt_set_id=prompt_set_id, metric=metric)
            adapter_path = output_dir / filename
            write_json(adapter_path, adapter)
            adapters.append(
                {
                    "prompt_set_id": prompt_set_id,
                    "metric": metric,
                    "adapter_id": adapter["adapter_id"],
                    "path": filename,
                    "schema_version": adapter["schema_version"],
                    "valid": True,
                }
            )
    package = {
        "schema_version": CYCLIC_SNO_ADAPTER_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "claim_classification": CYCLIC_SNO_ADAPTER_PACKAGE_CLAIM_CLASSIFICATION,
        "metric_bundle_manifest_id": metric_bundle_manifest.get("manifest_id"),
        "metric_bundle_artifact_uri": metric_bundle_manifest.get("artifact_uri"),
        "prompt_set_ids": prompt_set_ids,
        "metrics": metrics,
        "adapter_count": len(adapters),
        "adapters": adapters,
        "payload_policy": {
            "raw_payloads_embedded": False,
            "distance_matrices_embedded": False,
            "activations_embedded": False,
            "logits_embedded": False,
            "artifact_refs_only": True,
        },
        "limitations": [
            "metadata-only cyclic SNO adapter package; not SNO validity evidence",
            "indexes validated adapter contract files and does not embed raw matrices, prompts, activations, logits, tensors, or model outputs",
            "aggregate cyclic distance summaries are observer-frame proxies, not proof of topology recovery or behavior alignment",
        ],
    }
    write_json(output_dir / "adapter_index.json", package)
    return package


def _path_within_directory(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return False
    return True


def validate_adapter_package(package_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    adapter_validations: list[dict[str, Any]] = []
    prompt_metric_pairs: set[tuple[str, str]] = set()
    package_dir = package_dir.resolve()
    index_path = package_dir / "adapter_index.json"
    package: dict[str, Any] = {}
    if not index_path.exists():
        errors.append("missing_adapter_index")
    else:
        try:
            package = load_json(index_path)
        except Exception as exc:  # noqa: BLE001 - surface package parse failure as validation error.
            errors.append(f"invalid_adapter_index_json:{exc.__class__.__name__}")
    if package:
        if package.get("schema_version") != CYCLIC_SNO_ADAPTER_PACKAGE_SCHEMA_VERSION:
            errors.append("invalid_schema_version")
        if package.get("claim_classification") != CYCLIC_SNO_ADAPTER_PACKAGE_CLAIM_CLASSIFICATION:
            errors.append("invalid_claim_classification")
        adapters = package.get("adapters")
        if not isinstance(adapters, list):
            errors.append("adapters_must_be_list")
            adapters = []
        if package.get("adapter_count") != len(adapters):
            errors.append("adapter_count_mismatch")
        raw_policy = package.get("payload_policy")
        policy: dict[str, Any] = raw_policy if isinstance(raw_policy, dict) else {}
        for field in ["raw_payloads_embedded", "distance_matrices_embedded", "activations_embedded", "logits_embedded"]:
            if policy.get(field) is not False:
                errors.append(f"{field}_must_be_false")
        if policy.get("artifact_refs_only") is not True:
            errors.append("artifact_refs_only_must_be_true")
        prohibited_keys = walk_for_prohibited_keys(package)
        combined_index = json.dumps(package, sort_keys=True).lower()
        prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined_index]
        if prohibited_keys or prohibited_substrings:
            errors.append("prohibited_raw_payload_or_claim_marker_present_in_index")
        for raw_ref in adapters:
            if not isinstance(raw_ref, dict):
                errors.append("adapter_ref_must_be_object")
                continue
            prompt_set_id = raw_ref.get("prompt_set_id")
            metric = raw_ref.get("metric")
            if not isinstance(prompt_set_id, str) or not isinstance(metric, str):
                errors.append("adapter_ref_missing_prompt_set_or_metric")
                continue
            pair = (prompt_set_id, metric)
            if pair in prompt_metric_pairs:
                errors.append("duplicate_prompt_set_metric_pair")
            prompt_metric_pairs.add(pair)
            relative_path = raw_ref.get("path")
            if not isinstance(relative_path, str):
                errors.append("adapter_ref_missing_path")
                continue
            adapter_path = (package_dir / relative_path).resolve()
            if not _path_within_directory(adapter_path, package_dir):
                errors.append("adapter_path_escapes_package_dir")
                continue
            if not adapter_path.exists():
                errors.append("missing_adapter_file")
                continue
            try:
                adapter = load_json(adapter_path)
            except Exception as exc:  # noqa: BLE001 - surface adapter parse failure as validation error.
                errors.append(f"invalid_adapter_json:{exc.__class__.__name__}")
                continue
            adapter_validation = validate_model_facing_metric_adapter(adapter)
            adapter_validations.append(
                {
                    "path": relative_path,
                    "prompt_set_id": prompt_set_id,
                    "metric": metric,
                    "adapter_id": adapter.get("adapter_id"),
                    "valid": adapter_validation.get("valid"),
                    "errors": adapter_validation.get("errors"),
                }
            )
            if adapter_validation.get("valid") is not True:
                errors.append("invalid_adapter_file")
            if raw_ref.get("adapter_id") != adapter.get("adapter_id"):
                errors.append("adapter_id_mismatch")
            adapter_combined = json.dumps(adapter, sort_keys=True).lower()
            adapter_prohibited_keys = walk_for_prohibited_keys(adapter)
            adapter_prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in adapter_combined]
            if adapter_prohibited_keys or adapter_prohibited_substrings:
                errors.append("prohibited_raw_payload_or_claim_marker_present_in_adapter")
    return {
        "schema_version": CYCLIC_SNO_ADAPTER_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "package_dir": str(package_dir),
        "adapter_count": package.get("adapter_count") if package else None,
        "validated_adapter_count": len(adapter_validations),
        "adapter_validations": adapter_validations,
        "limitations": [
            "validates metadata-only cyclic SNO adapter package contracts only",
            "does not read raw artifact payloads or establish SNO validity on model activations",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a package of metadata-only SNO metric adapters from cyclic summaries.")
    _ = parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    _ = parser.add_argument("--metric-bundle", required=True, type=Path)
    _ = parser.add_argument("--metric-bundle-manifest", required=True, type=Path)
    _ = parser.add_argument("--prompt-set", action="append", dest="prompt_sets", required=True)
    _ = parser.add_argument("--metric", action="append", dest="metrics", default=None)
    _ = parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, Path(args.repo_root).resolve())
    metrics = args.metrics if args.metrics is not None else ["cosine_distance"]
    package = build_adapter_package(
        metric_bundle=load_json(Path(args.metric_bundle).resolve()),
        metric_bundle_manifest=load_json(Path(args.metric_bundle_manifest).resolve()),
        prompt_set_ids=list(args.prompt_sets),
        metrics=list(metrics),
        output_dir=output_dir,
    )
    print(json.dumps({"adapter_index": str(output_dir / "adapter_index.json"), "package": package}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only cyclic SNO metric adapter package.")
    _ = parser.add_argument("--package-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    validation = validate_adapter_package(Path(args.package_dir))
    print(json.dumps(validation, indent=2, sort_keys=True))
    if validation["valid"] is not True:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
