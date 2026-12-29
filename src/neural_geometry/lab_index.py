from __future__ import annotations

import argparse
from datetime import datetime
import html
import json
from pathlib import Path
import re
from typing import Any

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.lineage_disposition import (
    RETROSPECTIVE_FAMILY_MATRIX_SCHEMA_VERSION,
    STAGE1_FAMILY_MATRIX_CANONICAL_SHA256,
    validate_retrospective_family_disposition_matrix,
)
from neural_geometry.model_registry import DEFAULT_REGISTRY_ID, load_model_registry
from neural_geometry.prompt_sets import load_prompt_set
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, default_lab_paths, model_cache_snapshot_path, utc_timestamp


LAB_INDEX_SCHEMA_VERSION = "sno.local_lab_index.v1"
LAB_INDEX_EVIDENCE_CLASS = "LOCAL_LAB_METADATA_INDEX"
LAB_INDEX_CLAIM_CLASSIFICATION = "metadata_index_not_benchmark_claim"
MODEL_CARD_SCHEMA_VERSION = "sno.structural_model_card.v1"
MODEL_CARD_EVIDENCE_CLASS = "STRUCTURAL_MODEL_CARD_METADATA"
MODEL_CARD_CLAIM_CLASSIFICATION = "structural_model_card_not_benchmark_claim"
DASHBOARD_SCHEMA_VERSION = "sno.local_lab_dashboard.v1"
DASHBOARD_EVIDENCE_CLASS = "LOCAL_LAB_METADATA_DASHBOARD"
DASHBOARD_CLAIM_CLASSIFICATION = "metadata_dashboard_not_benchmark_claim"
DASHBOARD_VALIDATION_SCHEMA_VERSION = "sno.local_lab_dashboard_validation.v1"
REPORT_PACKAGE_SCHEMA_VERSION = "sno.local_lab_report_package.v1"
REPORT_PACKAGE_EVIDENCE_CLASS = "LOCAL_LAB_METADATA_REPORT_PACKAGE"
REPORT_PACKAGE_CLAIM_CLASSIFICATION = "metadata_report_package_not_benchmark_claim"
REPORT_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.local_lab_report_package_validation.v1"
CYCLIC_SNO_ADAPTER_PACKAGE_SCHEMA_VERSION = "sno.cyclic_sno_metric_adapter_package.v0"
ACTIVATION_OBSERVER_GATE_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_gate.v0"
ACTIVATION_OBSERVER_FAMILY_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_family_scale_up.v0"
DEFAULT_LINEAGE_DISPOSITION_PATH = Path("protocols/governance/pythia_cyclic_legacy_disposition_v1.json")
DEFAULT_FAMILY_DISPOSITION_PATH = Path(
    "protocols/governance/pythia_cyclic_family_disposition_matrix_v1.json"
)
UTC_TIMESTAMP_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")

REQUIRED_DASHBOARD_SUBSTRINGS = [
    "Neural Geometry Local Lab Dashboard",
    DASHBOARD_CLAIM_CLASSIFICATION,
    "Metadata-only observer frame",
    "Experiment operations view",
    "Gate health",
    "Run coverage",
    "Structure signal",
    "does not render prompts",
    "logits",
    "activations",
    "hidden states",
    "tensors",
    "top-token rows",
    "W&amp;B internals",
    "model weights",
    "Stage 1 retrospective dispositions",
]
REQUIRED_DASHBOARD_READINESS_LABELS = {"claim_blocked", "metadata_ready_needs_human_review"}
PROHIBITED_DASHBOARD_SUBSTRINGS = [
    "prompt_text",
    "top_tokens",
    "raw_logits",
    "hidden_states",
    "model_output",
    ".safetensors",
    ".jsonl",
    "final_token_layers",
    "validated sno",
    "proves topology recovery",
    "steering safe",
    "production ready",
]
REQUIRED_MODEL_CARD_SUBSTRINGS = [
    "Structural Model Card",
    MODEL_CARD_CLAIM_CLASSIFICATION,
    "Readiness label:",
    "metadata-only structural model card; not benchmark evidence",
    "Retrospective disposition",
]
REPORT_PACKAGE_MANIFEST_KEYS = {
    "schema_version",
    "created_at",
    "evidence_class",
    "claim_classification",
    "output_dir",
    "raw_payload_content_packaged",
    "artifact_scan_enabled",
    "index",
    "dashboard",
    "dashboard_validation",
    "dashboard_valid",
    "model_cards",
    "summary",
    "limitations",
    "manifest",
}
REPORT_PACKAGE_MODEL_CARD_KEYS = {
    "model_key",
    "path",
    "claim_classification",
    "readiness_label",
    "failed_gate_ids",
}
REPORT_PACKAGE_LIMITATIONS = [
    "metadata-only local lab report package; not benchmark evidence",
    "does not package prompt text, logits, activations, hidden states, tensors, top-token rows, metric arrays, W&B internals, or model weights",
    "does not validate SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, steering safety, or production readiness",
]
PROHIBITED_METADATA_KEYS = {
    "activation_values",
    "activations",
    "behavior_rows",
    "hidden_states",
    "logits",
    "metric_arrays",
    "model_output",
    "model_outputs",
    "payload_bytes",
    "prompt_text",
    "prompts",
    "raw_activations",
    "raw_logits",
    "raw_payload",
    "tensors",
    "top_tokens",
}

RAW_PAYLOAD_SCHEMA_VERSIONS = {
    "sno.cyclic_benchmark_behavior_row.v0",
}


def valid_utc_timestamp(value: object) -> bool:
    if not isinstance(value, str) or not UTC_TIMESTAMP_PATTERN.fullmatch(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        return False
    return True


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def protocol_json_paths(repo_root: Path, relative_dir: str) -> list[Path]:
    directory = repo_root / relative_dir
    if not directory.exists():
        return []
    return sorted(directory.glob("*.json"))


def candidate_json_paths(scan_roots: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for root in scan_roots:
        if root.is_file() and root.suffix == ".json":
            paths.append(root)
        elif root.is_dir():
            paths.extend(sorted(root.rglob("*.json")))
    return sorted({path.resolve() for path in paths})


def index_models(
    repo_root: Path,
    hf_hub_cache: Path,
    *,
    check_snapshot_presence: bool = True,
) -> list[dict[str, Any]]:
    registry = load_model_registry(repo_root, DEFAULT_REGISTRY_ID)
    models: list[dict[str, Any]] = []
    for spec in sorted(registry.values(), key=lambda item: item.model_key):
        snapshot_path = model_cache_snapshot_path(hf_hub_cache, spec.model_id, spec.revision)
        models.append(
            {
                "model_key": spec.model_key,
                "model_id": spec.model_id,
                "revision": spec.revision,
                "family": spec.family,
                "role": spec.role,
                "hidden_state_tensor_count": spec.hidden_state_tensor_count,
                "default_layer_indices": spec.default_layer_indices,
                "hf_snapshot_path": str(snapshot_path),
                "hf_snapshot_checked": check_snapshot_presence,
                "hf_snapshot_exists": snapshot_path.exists() if check_snapshot_presence else None,
            }
        )
    return models


def index_prompt_sets(repo_root: Path) -> list[dict[str, Any]]:
    prompt_sets: list[dict[str, Any]] = []
    for path in protocol_json_paths(repo_root, "protocols/prompt_sets"):
        prompt_set_id = path.stem
        try:
            prompt_set = load_prompt_set(repo_root, prompt_set_id)
        except Exception as exc:  # noqa: BLE001 - index records invalid fixtures without failing whole lab scan.
            prompt_sets.append({"prompt_set_id": prompt_set_id, "path": str(path), "valid": False, "error": str(exc)})
            continue
        operation = prompt_set.operation or {}
        prompt_sets.append(
            {
                "prompt_set_id": prompt_set.prompt_set_id,
                "path": str(path),
                "valid": True,
                "evidence_class": prompt_set.evidence_class,
                "claim_boundary": "prompt_set_fixture_not_model_evidence",
                "concept_family": prompt_set.concept_family,
                "ground_truth_topology": prompt_set.ground_truth_topology,
                "input_distribution": prompt_set.input_distribution,
                "default_token_position": prompt_set.default_token_position,
                "prompt_count": len(prompt_set.prompt_ids),
                "structure_type": prompt_set.structure.get("type") if prompt_set.structure else None,
                "structure_unit_count": len(prompt_set.structure_unit_ids or []),
                "operation_type": operation.get("type"),
                "operation_modulus": operation.get("modulus"),
                "candidate_fourier_periods": operation.get("candidate_fourier_periods"),
            }
        )
    return prompt_sets


def artifact_summary(item: dict[str, Any]) -> dict[str, Any]:
    path = Path(str(item.get("path", ""))) if item.get("path") else None
    return {
        "path": str(path) if path else None,
        "exists": path.exists() if path else False,
        "sha256": item.get("sha256"),
    }


def dict_value(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    return value if isinstance(value, dict) else {}


def prohibited_metadata_keys(value: object) -> list[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower()
            if normalized in PROHIBITED_METADATA_KEYS:
                found.add(normalized)
            found.update(prohibited_metadata_keys(child))
    elif isinstance(value, list):
        for child in value:
            found.update(prohibited_metadata_keys(child))
    return sorted(found)


def index_payload_run(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    artifacts = dict_value(payload, "artifacts")
    model_ref = dict_value(payload, "model_ref")
    wandb = dict_value(payload, "wandb")
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "benchmark_id": payload.get("benchmark_id"),
        "run_id": payload.get("run_id"),
        "run_manifest_id": payload.get("run_manifest_id"),
        "claim_classification": payload.get("claim_classification"),
        "model_key": model_ref.get("model_key") or infer_model_key(payload),
        "model_snapshot_path": payload.get("model_snapshot_path"),
        "device": payload.get("device"),
        "requested_device": payload.get("requested_device"),
        "prompt_set_count": payload.get("prompt_set_count"),
        "activation_tensor_count": payload.get("activation_tensor_count"),
        "behavior_row_count": payload.get("behavior_row_count"),
        "prompt_text_persisted": payload.get("prompt_text_persisted"),
        "raw_payloads_in_git": payload.get("raw_payloads_in_git"),
        "wandb": {
            "attempted": wandb.get("attempted"),
            "mode": wandb.get("mode"),
            "run_id": wandb.get("run_id"),
            "prompts_logged": wandb.get("prompts_logged"),
            "raw_activations_logged": wandb.get("raw_activations_logged"),
            "raw_logits_logged": wandb.get("raw_logits_logged"),
        },
        "artifacts": {kind: artifact_summary(value) for kind, value in artifacts.items() if isinstance(value, dict)},
    }


def infer_model_key(payload: dict[str, Any]) -> str | None:
    snapshot = str(payload.get("model_snapshot_path", ""))
    model_id = str(payload.get("model_id", ""))
    model_text = f"{snapshot} {model_id}"
    if "pythia-12b" in model_text:
        return "pythia12b"
    if "pythia-6.9b" in model_text:
        return "pythia6_9b"
    if "pythia-2.8b" in model_text:
        return "pythia2_8b"
    if "pythia-1.4b" in model_text:
        return "pythia1_4b"
    if "pythia-1b" in model_text:
        return "pythia1b"
    if "pythia-410m" in model_text:
        return "pythia410m"
    if "pythia-160m" in model_text:
        return "pythia160m"
    if "pythia-70m" in model_text:
        return "pythia70m"
    if "distilgpt2" in model_text:
        return "distilgpt2"
    if "gpt2" in model_text:
        return "gpt2"
    return None


def index_gate_report(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    gate_results = payload.get("gate_results", [])
    gates = [gate for gate in gate_results if isinstance(gate, dict)]
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "benchmark_id": payload.get("benchmark_id"),
        "gate_report_id": payload.get("gate_report_id"),
        "evidence_class": payload.get("evidence_class"),
        "claim_classification": payload.get("claim_classification"),
        # sno.gate_report.v0 has no typed model-binding relation. Keep scanned
        # reports global until a versioned contract provides one.
        "model_key": None,
        "model_binding_status": "unbound",
        "overall_status": payload.get("overall_status"),
        "human_review_required": payload.get("human_review_required"),
        "gate_statuses": {str(gate.get("gate_id")): gate.get("status") for gate in gates},
        "failing_gate_ids": [str(gate.get("gate_id")) for gate in gates if gate.get("status") != "PASS"],
    }


def index_family_diagnostic(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    families = [family for family in payload.get("families", []) if isinstance(family, dict)]
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "benchmark_id": payload.get("benchmark_id"),
        "evidence_class": payload.get("evidence_class"),
        "claim_classification": payload.get("claim_classification"),
        "family_count": payload.get("family_count", len(families)),
        "families": [
            {
                "prompt_set_id": family.get("prompt_set_id"),
                "role": family.get("role"),
                "control_category": family.get("control_category"),
                "structure_type": family.get("structure_type"),
                "diagnostic_flags": family.get("diagnostic_flags", []),
                "passed_g3_neighbor_separation": family.get("passed_g3_neighbor_separation"),
                "adjacency_auc": family.get("adjacency_auc"),
                "edge_recall_at_edge_count": ((family.get("g5_decomposition") or {}).get("edge_rank_recovery") or {}).get("recall_at_edge_count"),
                "topology_signature_passed": ((family.get("g5_decomposition") or {}).get("exact_graph_signature") or {}).get("passed"),
            }
            for family in families
        ],
    }


def index_behavior_diagnostic(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    families = [family for family in payload.get("families", []) if isinstance(family, dict)]
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "benchmark_id": payload.get("benchmark_id"),
        "evidence_class": payload.get("evidence_class"),
        "claim_classification": payload.get("claim_classification"),
        "family_count": payload.get("family_count", len(families)),
        "evaluated_prompt_count": payload.get("evaluated_prompt_count"),
        "overall_top1_hit_rate": payload.get("overall_top1_hit_rate"),
        "overall_top5_hit_rate": payload.get("overall_top5_hit_rate"),
        "families": [
            {
                "prompt_set_id": family.get("prompt_set_id"),
                "role": family.get("role"),
                "operation_type": family.get("operation_type"),
                "evaluated_prompt_count": family.get("evaluated_prompt_count"),
                "top1_hit_rate": family.get("top1_hit_rate"),
                "top3_hit_rate": family.get("top3_hit_rate"),
                "top5_hit_rate": family.get("top5_hit_rate"),
            }
            for family in families
        ],
    }


def best_structure_metric(payload: dict[str, Any]) -> dict[str, Any]:
    best: dict[str, Any] = {}
    for layer in payload.get("layers", []):
        if not isinstance(layer, dict):
            continue
        layer_index = layer.get("layer_index")
        metrics = layer.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        for metric_name, metric in metrics.items():
            if not isinstance(metric, dict):
                continue
            candidate = {
                "layer_index": layer_index,
                "metric": metric_name,
                "observed_spearman": metric.get("observed_spearman"),
                "permutation_percentile": metric.get("permutation_percentile"),
                "p_upper": metric.get("p_upper"),
                "passed_exploratory_gate": metric.get("passed_exploratory_gate"),
            }
            if best_metric_is_better(candidate, best):
                best = candidate
    return best


def best_metric_is_better(candidate: dict[str, Any], incumbent: dict[str, Any]) -> bool:
    if not incumbent:
        return True
    candidate_passed = bool(candidate.get("passed_exploratory_gate"))
    incumbent_passed = bool(incumbent.get("passed_exploratory_gate"))
    if candidate_passed != incumbent_passed:
        return candidate_passed
    candidate_percentile = float(candidate.get("permutation_percentile") or float("-inf"))
    incumbent_percentile = float(incumbent.get("permutation_percentile") or float("-inf"))
    if candidate_percentile != incumbent_percentile:
        return candidate_percentile > incumbent_percentile
    candidate_spearman = float(candidate.get("observed_spearman") or float("-inf"))
    incumbent_spearman = float(incumbent.get("observed_spearman") or float("-inf"))
    return candidate_spearman > incumbent_spearman


def index_structure_recovery_report(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    structure = dict_value(payload, "structure")
    exploratory_gate = dict_value(payload, "exploratory_gate")
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "evidence_class": payload.get("evidence_class"),
        "run_id": payload.get("run_id"),
        "model_key": infer_model_key(payload),
        "model_id": payload.get("model_id"),
        "model_revision": payload.get("model_revision"),
        "prompt_set_id": payload.get("prompt_set_id"),
        "prompt_set_sha256": payload.get("prompt_set_sha256"),
        "concept_family": payload.get("concept_family"),
        "ground_truth_topology": payload.get("ground_truth_topology"),
        "structure_type": structure.get("type"),
        "distance_unit_count": len(payload.get("distance_unit_ids", []) or []),
        "layer_indices": [layer.get("layer_index") for layer in payload.get("layers", []) if isinstance(layer, dict)],
        "exploratory_gate_passed": exploratory_gate.get("passed"),
        "prompt_text_persisted": payload.get("prompt_text_persisted"),
        "best_metric": best_structure_metric(payload),
    }


def suite_pair_model_keys(pair: dict[str, Any]) -> set[str]:
    model_key = pair.get("model_key")
    return {str(model_key)} if model_key else set()


def index_smoke_suite_summary(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    pairs = [pair for pair in payload.get("pairs", []) if isinstance(pair, dict)]
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "evidence_class": payload.get("evidence_class"),
        "suite_id": payload.get("suite_id"),
        "passed": payload.get("passed"),
        "pair_count": payload.get("pair_count", len(pairs)),
        "model_keys": sorted({key for pair in pairs for key in suite_pair_model_keys(pair)}),
        "pairs": [
            {
                "pair_id": pair.get("pair_id"),
                "model_key": pair.get("model_key"),
                "passed": pair.get("passed"),
                "expected": pair.get("expected"),
                "layer_policy_matched": pair.get("layer_policy_matched"),
                "positive_prompt_set_id": dict_value(pair, "positive").get("prompt_set_id"),
                "positive_gate_passed": dict_value(pair, "positive").get("exploratory_gate_passed"),
                "positive_best_metric": dict_value(pair, "positive").get("best_metric"),
                "control_prompt_set_id": dict_value(pair, "control").get("prompt_set_id"),
                "control_gate_passed": dict_value(pair, "control").get("exploratory_gate_passed"),
                "control_best_metric": dict_value(pair, "control").get("best_metric"),
            }
            for pair in pairs
        ],
    }


def index_mfkan_replay_sensitivity_package(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    files = dict_value(payload, "files")
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "evidence_class": payload.get("evidence_class"),
        "claim_classification": payload.get("claim_classification"),
        "source_report_schema_version": payload.get("source_report_schema_version"),
        "source_report_claim_classification": payload.get("source_report_claim_classification"),
        "validation_valid": payload.get("validation_valid"),
        "files": {
            name: {"path": dict_value(files, name).get("path"), "sha256": dict_value(files, name).get("sha256")}
            for name in ["mfkan_replay_sensitivity", "validation", "summary"]
            if isinstance(files.get(name), dict)
        },
        "limitations": payload.get("limitations", []),
    }


def index_activation_extraction_report(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    boundary = dict_value(payload, "payload_boundary")
    hashes = dict_value(payload, "payload_artifact_hashes")
    feature_families = payload.get("feature_families", [])
    rows = [row for row in payload.get("summary_rows", []) if isinstance(row, dict)]
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "evidence_class": payload.get("evidence_class"),
        "claim_classification": payload.get("claim_classification"),
        "report_id": payload.get("report_id"),
        "source_contract_id": payload.get("source_contract_id"),
        "source_activation_dataset_manifest_id": payload.get("source_activation_dataset_manifest_id"),
        "summary_row_count": payload.get("summary_row_count", len(rows)),
        "feature_family_count": len(feature_families) if isinstance(feature_families, list) else 0,
        "feature_families": feature_families if isinstance(feature_families, list) else [],
        "payload_boundary": {
            "explicit_payload_command_used": boundary.get("explicit_payload_command_used"),
            "input_paths_rendered": boundary.get("input_paths_rendered"),
            "raw_tensor_values_rendered": boundary.get("raw_tensor_values_rendered"),
            "behavior_tokens_rendered": boundary.get("behavior_tokens_rendered"),
            "metric_distance_matrices_rendered": boundary.get("metric_distance_matrices_rendered"),
            "raw_feature_vectors_rendered": boundary.get("raw_feature_vectors_rendered"),
        },
        "artifact_hashes_present": {
            "state_tensor_payload_sha256": bool(hashes.get("state_tensor_payload_sha256")),
            "behavior_payload_sha256": bool(hashes.get("behavior_payload_sha256")),
            "metric_bundle_payload_sha256": bool(hashes.get("metric_bundle_payload_sha256")),
        },
        "summary_rows": [
            {
                "row_id": row.get("row_id"),
                "layer_index": row.get("layer_index"),
                "unit_scope": row.get("unit_scope"),
                "unit_count": row.get("unit_count"),
                "coordinate_dimension": row.get("coordinate_dimension"),
            }
            for row in rows
        ],
        "limitations": payload.get("limitations", []),
    }


def index_cyclic_sno_adapter_package(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    from neural_geometry.cyclic_sno_metric_adapter_package import validate_adapter_package

    validation = validate_adapter_package(path.parent)
    adapters = [adapter for adapter in payload.get("adapters", []) if isinstance(adapter, dict)]
    return {
        "path": str(path),
        "package_dir": str(path.parent),
        "schema_version": payload.get("schema_version"),
        "claim_classification": payload.get("claim_classification"),
        "metric_bundle_manifest_id": payload.get("metric_bundle_manifest_id"),
        "metric_bundle_artifact_uri": payload.get("metric_bundle_artifact_uri"),
        "adapter_count": payload.get("adapter_count", len(adapters)),
        "validated": validation.get("valid"),
        "validation_errors": validation.get("errors", []),
        "validated_adapter_count": validation.get("validated_adapter_count"),
        "prompt_set_ids": payload.get("prompt_set_ids", []),
        "metrics": payload.get("metrics", []),
        "adapters": [
            {
                "prompt_set_id": adapter.get("prompt_set_id"),
                "metric": adapter.get("metric"),
                "adapter_id": adapter.get("adapter_id"),
                "path": adapter.get("path"),
                "valid": adapter.get("valid"),
            }
            for adapter in adapters
        ],
        "limitations": payload.get("limitations", []),
    }


def index_activation_observer_gate(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    from neural_geometry.signature_fidelity_activation_observer_gate import validate_activation_observer_gate_report

    validation = validate_activation_observer_gate_report(payload)
    gate_set = dict_value(payload, "gate_set")
    gates = [gate for gate in gate_set.get("gates", []) if isinstance(gate, dict)]
    decision = dict_value(payload, "decision_boundary")
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "evidence_class": payload.get("evidence_class"),
        "claim_classification": payload.get("claim_classification"),
        "validated": validation.get("valid"),
        "validation_errors": validation.get("errors", []),
        "overall_status": gate_set.get("overall_status"),
        "overall_passed": gate_set.get("overall_passed"),
        "passed_gate_count": gate_set.get("passed_gate_count"),
        "failed_gate_count": gate_set.get("failed_gate_count"),
        "failed_gate_ids": [str(gate.get("gate_id")) for gate in gates if gate.get("passed") is not True],
        "gate_statuses": {str(gate.get("gate_id")): gate.get("status") for gate in gates},
        "decision_status": decision.get("status"),
        "next_allowed_step": decision.get("next_allowed_step"),
        "limitations": payload.get("limitations", []),
    }


def index_activation_observer_family_scale_up(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    from neural_geometry.signature_fidelity_activation_observer_family import (
        validate_activation_observer_family_scale_up,
    )

    validation = validate_activation_observer_family_scale_up(payload)
    rows = [row for row in payload.get("model_rows", []) if isinstance(row, dict)]
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "evidence_class": payload.get("evidence_class"),
        "claim_classification": payload.get("claim_classification"),
        "validated": validation.get("valid"),
        "validation_errors": validation.get("errors", []),
        "model_count": payload.get("model_count", len(rows)),
        "models_ready_for_scale_up_count": payload.get("models_ready_for_scale_up_count"),
        "blocked_model_count": payload.get("blocked_model_count"),
        "scale_up_status_counts": payload.get("scale_up_status_counts", {}),
        "model_rows": [
            {
                "model_key": row.get("model_key"),
                "family": row.get("family"),
                "readiness": row.get("readiness"),
                "snapshot_present": row.get("snapshot_present"),
                "gate_present": dict_value(row, "activation_observer_gate").get("present"),
                "gate_valid": dict_value(row, "activation_observer_gate").get("valid"),
                "gate_overall_passed": dict_value(row, "activation_observer_gate").get("overall_passed"),
                "gate_failed_gate_ids": dict_value(row, "activation_observer_gate").get("failed_gate_ids", []),
                "scale_up_status": row.get("scale_up_status"),
                "blocking_reasons": row.get("blocking_reasons", []),
            }
            for row in rows
        ],
        "limitations": payload.get("limitations", []),
    }


def index_retrospective_family_disposition_matrix(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    attestation = dict_value(payload, "historical_gate_report_attestation")
    rows = [row for row in payload.get("rows", []) if isinstance(row, dict)]
    return {
        "path": str(path.resolve()),
        "canonical_sha256": canonical_json_sha256(payload),
        "schema_version": payload.get("schema_version"),
        "matrix_id": payload.get("matrix_id"),
        "evidence_class": payload.get("evidence_class"),
        "claim_classification": payload.get("claim_classification"),
        "raw_payloads_inspected": payload.get("raw_payloads_inspected"),
        "gate_results_recomputed": payload.get("gate_results_recomputed"),
        "historical_gate_report_attestation": {
            "attestation_id": attestation.get("attestation_id"),
            "gate_report_id": attestation.get("gate_report_id"),
            "sha256": attestation.get("sha256"),
            "lineage_id": attestation.get("lineage_id"),
            "model_key": attestation.get("model_key"),
            "overall_status": attestation.get("overall_status"),
            "failed_gate_ids": attestation.get("failed_gate_ids", []),
            "binding_basis": attestation.get("binding_basis"),
            "source_report_has_typed_lineage_binding": attestation.get(
                "source_report_has_typed_lineage_binding"
            ),
        },
        "rows": [
            {
                "disposition_subject_sha256": row.get("disposition_subject_sha256"),
                "lineage_id": row.get("lineage_id"),
                "benchmark_id": row.get("benchmark_id"),
                "model_key": row.get("model_key"),
                "model_revision": row.get("model_revision"),
                "run_id": row.get("run_id"),
                "run_manifest_id": row.get("run_manifest_id"),
                "observer_frame": row.get("observer_frame"),
                "manifest_id_collision": row.get("manifest_id_collision"),
                "missing_or_invalid_confirmatory_provenance": row.get(
                    "missing_or_invalid_confirmatory_provenance", []
                ),
                "disposition_status": row.get("disposition_status"),
                "reason_codes": row.get("reason_codes", []),
                "retrospective_gating_authorized": row.get("retrospective_gating_authorized"),
                "family_aggregation_authorized": row.get("family_aggregation_authorized"),
                "scientific_claim_authorized": row.get("scientific_claim_authorized"),
                "aggregate_conclusion_included": row.get("aggregate_conclusion_included"),
                "dimension_coverage": row.get("dimension_coverage"),
                "gate_report": row.get("gate_report"),
            }
            for row in rows
        ],
        "summary": payload.get("summary", {}),
        "limitations": payload.get("limitations", []),
    }


def index_known_json_files(paths: list[Path]) -> dict[str, list[dict[str, Any]]]:
    indexed: dict[str, list[dict[str, Any]]] = {
        "payload_runs": [],
        "gate_reports": [],
        "family_diagnostics": [],
        "behavior_diagnostics": [],
        "structure_recovery_reports": [],
        "smoke_suite_summaries": [],
        "mfkan_replay_sensitivity_packages": [],
        "activation_extraction_reports": [],
        "cyclic_sno_adapter_packages": [],
        "activation_observer_gates": [],
        "activation_observer_family_scale_ups": [],
        "invalid_json_files": [],
        "ignored_json_files": [],
    }
    for path in paths:
        payload = read_json(path)
        if payload is None:
            indexed["invalid_json_files"].append({"path": str(path), "reason": "not_json_object"})
            continue
        schema = payload.get("schema_version")
        if schema in RAW_PAYLOAD_SCHEMA_VERSIONS:
            indexed["ignored_json_files"].append({"path": str(path), "reason": "raw_payload_schema_not_indexed"})
        elif schema == "sno.cyclic_benchmark_payload_run_summary.v0":
            indexed["payload_runs"].append(index_payload_run(path, payload))
        elif schema == "sno.gate_report.v0":
            indexed["gate_reports"].append(index_gate_report(path, payload))
        elif schema == "sno.cyclic_family_diagnostics.v0":
            indexed["family_diagnostics"].append(index_family_diagnostic(path, payload))
        elif schema == "sno.cyclic_behavior_diagnostics.v0":
            indexed["behavior_diagnostics"].append(index_behavior_diagnostic(path, payload))
        elif schema == "sno.structure_recovery_report.v0":
            indexed["structure_recovery_reports"].append(index_structure_recovery_report(path, payload))
        elif schema == "sno.smoke_suite_summary.v0":
            indexed["smoke_suite_summaries"].append(index_smoke_suite_summary(path, payload))
        elif schema == "sno.signature_fidelity_mfkan_replay_sensitivity_package.v0":
            indexed["mfkan_replay_sensitivity_packages"].append(index_mfkan_replay_sensitivity_package(path, payload))
        elif schema == "sno.signature_fidelity_activation_extraction_report.v0":
            indexed["activation_extraction_reports"].append(index_activation_extraction_report(path, payload))
        elif schema == CYCLIC_SNO_ADAPTER_PACKAGE_SCHEMA_VERSION:
            indexed["cyclic_sno_adapter_packages"].append(index_cyclic_sno_adapter_package(path, payload))
        elif schema == ACTIVATION_OBSERVER_GATE_SCHEMA_VERSION:
            indexed["activation_observer_gates"].append(index_activation_observer_gate(path, payload))
        elif schema == ACTIVATION_OBSERVER_FAMILY_SCHEMA_VERSION:
            indexed["activation_observer_family_scale_ups"].append(index_activation_observer_family_scale_up(path, payload))
    return indexed


def index_wandb_offline_runs(wandb_dir: Path) -> list[dict[str, Any]]:
    root = wandb_dir / "wandb"
    if not root.exists():
        return []
    runs = []
    for path in sorted(root.glob("offline-run-*")):
        runs.append({"path": str(path), "run_dir": path.name, "exists": path.exists(), "content_indexed": False})
    return runs


def default_scan_roots(lab_root: Path, run_root: Path) -> list[Path]:
    roots = [run_root, lab_root / "reports"]
    return [root for root in roots if root.exists()]


def build_lab_index(
    *,
    repo_root: Path,
    output_path: Path | None = None,
    scan_roots: list[Path] | None = None,
    lab_root: Path | None = None,
    hf_hub_cache: Path | None = None,
    wandb_dir: Path | None = None,
    run_root: Path | None = None,
    family_disposition_matrix_path: Path | None = None,
    artifact_scan_enabled: bool = True,
) -> dict[str, Any]:
    paths = default_lab_paths()
    resolved_lab_root = (lab_root or paths.lab_root).expanduser().resolve()
    resolved_hf_cache = (hf_hub_cache or paths.hf_hub_cache).expanduser().resolve()
    resolved_wandb_dir = (wandb_dir or paths.wandb_dir).expanduser().resolve()
    resolved_run_root = (run_root or paths.run_root).expanduser().resolve()
    if family_disposition_matrix_path is not None and artifact_scan_enabled:
        raise ValueError("--family-disposition-matrix requires --no-artifact-scan")
    if not artifact_scan_enabled and scan_roots:
        raise ValueError("--no-artifact-scan cannot be combined with --scan-root")
    roots = (
        [
            root.expanduser().resolve()
            for root in (scan_roots if scan_roots is not None else default_scan_roots(resolved_lab_root, resolved_run_root))
        ]
        if artifact_scan_enabled
        else []
    )
    indexed = index_known_json_files(candidate_json_paths(roots)) if artifact_scan_enabled else index_known_json_files([])
    retrospective_matrices: list[dict[str, Any]] = []
    if family_disposition_matrix_path is not None:
        declared_matrix_path = family_disposition_matrix_path.expanduser()
        matrix_path = declared_matrix_path.resolve()
        canonical_matrix_path = (repo_root.resolve() / DEFAULT_FAMILY_DISPOSITION_PATH).resolve()
        if declared_matrix_path.is_symlink() or matrix_path != canonical_matrix_path:
            raise ValueError(
                "family disposition matrix must be the canonical repository governance artifact"
            )
        if not matrix_path.is_file() or matrix_path.is_symlink():
            raise ValueError("family disposition matrix must be an explicit JSON file")
        matrix = load_json_object(matrix_path)
        if canonical_json_sha256(matrix) != STAGE1_FAMILY_MATRIX_CANONICAL_SHA256:
            raise ValueError("family disposition matrix does not match the frozen Stage 1 canonical digest")
        disposition_path = (repo_root / DEFAULT_LINEAGE_DISPOSITION_PATH).resolve()
        disposition = load_json_object(disposition_path)
        matrix_validation = validate_retrospective_family_disposition_matrix(disposition, matrix)
        if not matrix_validation["valid"]:
            raise ValueError(
                "invalid family disposition matrix: " + ", ".join(matrix_validation["errors"])
            )
        retrospective_matrices.append(index_retrospective_family_disposition_matrix(matrix_path, matrix))
    if not artifact_scan_enabled and not retrospective_matrices:
        raise ValueError("--no-artifact-scan requires --family-disposition-matrix")
    models = index_models(
        repo_root,
        resolved_hf_cache,
        check_snapshot_presence=artifact_scan_enabled,
    )
    model_revisions = {
        str(model.get("model_key")): str(model.get("revision"))
        for model in models
        if model.get("model_key") and model.get("revision")
    }
    for matrix in retrospective_matrices:
        for row in matrix.get("rows", []):
            if not isinstance(row, dict):
                continue
            model_key = str(row.get("model_key"))
            if model_revisions.get(model_key) != row.get("model_revision"):
                raise ValueError(
                    f"retrospective disposition revision does not match the model registry: {model_key}"
                )
    index: dict[str, Any] = {
        "schema_version": LAB_INDEX_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": LAB_INDEX_EVIDENCE_CLASS,
        "claim_classification": LAB_INDEX_CLAIM_CLASSIFICATION,
        "repo_root": str(repo_root.resolve()),
        "lab_root": str(resolved_lab_root),
        "hf_hub_cache": str(resolved_hf_cache),
        "run_root": str(resolved_run_root),
        "wandb_dir": str(resolved_wandb_dir),
        "scan_roots": [str(root) for root in roots],
        "artifact_scan_enabled": artifact_scan_enabled,
        "raw_payload_content_indexed": False,
        "models": models,
        "prompt_sets": index_prompt_sets(repo_root),
        "payload_runs": indexed["payload_runs"],
        "gate_reports": indexed["gate_reports"],
        "family_diagnostics": indexed["family_diagnostics"],
        "behavior_diagnostics": indexed["behavior_diagnostics"],
        "structure_recovery_reports": indexed["structure_recovery_reports"],
        "smoke_suite_summaries": indexed["smoke_suite_summaries"],
        "mfkan_replay_sensitivity_packages": indexed["mfkan_replay_sensitivity_packages"],
        "activation_extraction_reports": indexed["activation_extraction_reports"],
        "cyclic_sno_adapter_packages": indexed["cyclic_sno_adapter_packages"],
        "activation_observer_gates": indexed["activation_observer_gates"],
        "activation_observer_family_scale_ups": indexed["activation_observer_family_scale_ups"],
        "retrospective_family_disposition_matrices": retrospective_matrices,
        "wandb_offline_runs": index_wandb_offline_runs(resolved_wandb_dir) if artifact_scan_enabled else [],
        "invalid_json_files": indexed["invalid_json_files"],
        "ignored_json_files": indexed["ignored_json_files"],
        "limitations": [
            "metadata index only; does not render prompt text, logits, activations, hidden states, top-token payload rows, tensors, distance matrices, or W&B internals",
            "does not validate SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, steering safety, or production readiness",
            "artifact existence is local filesystem metadata and does not imply claim readiness",
            "Stage 1 no-artifact-scan mode reads only the explicit validated family disposition matrix and repo contracts",
        ],
    }
    index["summary"] = {
        "model_count": len(index["models"]),
        "prompt_set_count": len(index["prompt_sets"]),
        "payload_run_count": len(index["payload_runs"]),
        "gate_report_count": len(index["gate_reports"]),
        "family_diagnostic_count": len(index["family_diagnostics"]),
        "behavior_diagnostic_count": len(index["behavior_diagnostics"]),
        "structure_recovery_report_count": len(index["structure_recovery_reports"]),
        "smoke_suite_summary_count": len(index["smoke_suite_summaries"]),
        "mfkan_replay_sensitivity_package_count": len(index["mfkan_replay_sensitivity_packages"]),
        "activation_extraction_report_count": len(index["activation_extraction_reports"]),
        "cyclic_sno_adapter_package_count": len(index["cyclic_sno_adapter_packages"]),
        "activation_observer_gate_count": len(index["activation_observer_gates"]),
        "activation_observer_family_scale_up_count": len(index["activation_observer_family_scale_ups"]),
        "retrospective_family_disposition_matrix_count": len(retrospective_matrices),
        "retrospective_quarantined_payload_count": sum(
            int(dict_value(matrix, "summary").get("quarantined_exploratory_only_count") or 0)
            for matrix in retrospective_matrices
        ),
        "retrospective_manifest_collision_payload_count": sum(
            int(dict_value(matrix, "summary").get("manifest_collision_payload_count") or 0)
            for matrix in retrospective_matrices
        ),
        "retrospective_aggregate_exclusion_count": sum(
            int(dict_value(matrix, "summary").get("excluded_from_aggregate_count") or 0)
            for matrix in retrospective_matrices
        ),
        "retrospective_historical_failed_gate_report_count": sum(
            int(dict_value(matrix, "summary").get("historical_failed_gate_report_count") or 0)
            for matrix in retrospective_matrices
        ),
        "failed_activation_observer_gate_count": sum(1 for gate in index["activation_observer_gates"] if gate.get("overall_passed") is not True),
        "blocked_activation_observer_family_model_count": sum(
            1
            for family in index["activation_observer_family_scale_ups"]
            for row in family.get("model_rows", [])
            if row.get("scale_up_status") != "ready_for_family_scale_up_execution"
        ),
        "wandb_offline_run_count": len(index["wandb_offline_runs"]),
        "failed_gate_report_count": sum(1 for report in index["gate_reports"] if report.get("overall_status") != "PASS"),
        "unbound_gate_report_count": sum(1 for report in index["gate_reports"] if report.get("model_key") is None),
    }
    if output_path is not None:
        assert_path_outside_repo(output_path, repo_root)
        write_json(output_path, index)
    return index


def model_card_from_index(index: dict[str, Any], *, model_key: str) -> dict[str, Any]:
    models = [model for model in index.get("models", []) if model.get("model_key") == model_key]
    if not models:
        raise ValueError(f"model_key {model_key!r} not found in lab index")
    runs = [run for run in index.get("payload_runs", []) if run.get("model_key") == model_key]
    all_gate_reports = [report for report in index.get("gate_reports", []) if isinstance(report, dict)]
    gate_reports = [report for report in all_gate_reports if report.get("model_key") == model_key]
    unbound_gate_reports = [report for report in all_gate_reports if report.get("model_key") is None]
    family_diagnostics = index.get("family_diagnostics", [])
    behavior_diagnostics = index.get("behavior_diagnostics", [])
    structure_reports = [
        report for report in index.get("structure_recovery_reports", []) if report.get("model_key") in {model_key, None}
    ]
    smoke_suites = [
        suite for suite in index.get("smoke_suite_summaries", []) if model_key in set(suite.get("model_keys", []))
    ]
    cyclic_sno_adapter_packages = [
        package for package in index.get("cyclic_sno_adapter_packages", []) if isinstance(package, dict)
    ]
    activation_observer_gates = [gate for gate in index.get("activation_observer_gates", []) if isinstance(gate, dict)]
    activation_family_rows = [
        row
        for family in index.get("activation_observer_family_scale_ups", [])
        if isinstance(family, dict)
        for row in family.get("model_rows", [])
        if isinstance(row, dict) and row.get("model_key") == model_key
    ]
    retrospective_dispositions = [
        row
        for matrix in index.get("retrospective_family_disposition_matrices", [])
        if isinstance(matrix, dict)
        for row in matrix.get("rows", [])
        if isinstance(row, dict) and row.get("model_key") == model_key
    ]
    retrospective_failed_gates = {
        str(gate_id)
        for row in retrospective_dispositions
        for gate_id in dict_value(row, "gate_report").get("failed_gate_ids", [])
        if gate_id
    }
    failed_gates = sorted(
        {gate for report in gate_reports for gate in report.get("failing_gate_ids", [])}
        | retrospective_failed_gates
    )
    disposition_claim_blocked = any(
        row.get("disposition_status") == "quarantined_exploratory_only"
        or row.get("aggregate_conclusion_included") is False
        for row in retrospective_dispositions
    )
    smoke_prompt_sets = {
        str(report.get("prompt_set_id"))
        for report in structure_reports
        if report.get("prompt_set_id")
    }
    suite_prompt_sets = {
        str(prompt_set_id)
        for suite in smoke_suites
        for pair in suite.get("pairs", [])
        for prompt_set_id in (pair.get("positive_prompt_set_id"), pair.get("control_prompt_set_id"))
        if prompt_set_id
    }
    return {
        "schema_version": MODEL_CARD_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": MODEL_CARD_EVIDENCE_CLASS,
        "claim_classification": MODEL_CARD_CLAIM_CLASSIFICATION,
        "model": models[0],
        "run_count": len(runs),
        "gate_report_count": len(gate_reports),
        "unbound_gate_report_count": len(unbound_gate_reports),
        "failed_gate_ids": failed_gates,
        "family_diagnostic_count": len(family_diagnostics),
        "behavior_diagnostic_count": len(behavior_diagnostics),
        "structure_recovery_report_count": len(structure_reports),
        "smoke_suite_summary_count": len(smoke_suites),
        "cyclic_sno_adapter_package_count": len(cyclic_sno_adapter_packages),
        "activation_observer_gate_count": len(activation_observer_gates),
        "activation_observer_family_row_count": len(activation_family_rows),
        "structure_recovery_reports": structure_reports,
        "smoke_suite_summaries": smoke_suites,
        "cyclic_sno_adapter_packages": cyclic_sno_adapter_packages,
        "activation_observer_gates": activation_observer_gates,
        "activation_observer_family_rows": activation_family_rows,
        "retrospective_dispositions": retrospective_dispositions,
        "prompt_set_ids_seen": sorted(
            {
                str(family.get("prompt_set_id"))
                for diagnostic in family_diagnostics + behavior_diagnostics
                for family in diagnostic.get("families", [])
                if family.get("prompt_set_id")
            }
            | smoke_prompt_sets
            | suite_prompt_sets
            | {
                str(prompt_set_id)
                for package in cyclic_sno_adapter_packages
                for prompt_set_id in package.get("prompt_set_ids", [])
                if prompt_set_id
            }
        ),
        "readiness_label": (
            "claim_blocked" if failed_gates or disposition_claim_blocked else "metadata_ready_needs_human_review"
        ),
        "limitations": [
            "metadata-only structural model card; not benchmark evidence",
            "failed gates block SNO, topology, behavior-alignment, arithmetic-mechanism, H1/H2, and steering claims",
            "quarantined retrospective rows remain excluded from gating, family aggregation, and scientific claims",
            "raw prompts, logits, activations, hidden states, tensors, top-token rows, and W&B internals are not rendered",
        ],
    }


def model_card_markdown(card: dict[str, Any]) -> str:
    model = card["model"]
    lines = [
        f"# Structural Model Card: {model['model_key']}",
        "",
        f"Claim classification: `{card['claim_classification']}`",
        f"Readiness label: `{card['readiness_label']}`",
        "",
        "## Model identity",
        "",
        f"- Model ID: `{model['model_id']}`",
        f"- Revision: `{model['revision']}`",
        f"- Family: `{model['family']}`",
        f"- Local HF snapshot checked: `{model['hf_snapshot_checked']}`",
        f"- Local HF snapshot exists: `{model['hf_snapshot_exists']}`",
        "",
        "## Indexed evidence surface",
        "",
        f"- Payload runs: {card['run_count']}",
        f"- Model-bound gate reports: {card['gate_report_count']}",
        f"- Unbound gate reports excluded from this card: {card['unbound_gate_report_count']}",
        f"- Family diagnostics: {card['family_diagnostic_count']}",
        f"- Behavior diagnostics: {card['behavior_diagnostic_count']}",
        f"- Structure recovery smoke reports: {card['structure_recovery_report_count']}",
        f"- Smoke suite summaries: {card['smoke_suite_summary_count']}",
        f"- Cyclic SNO adapter packages: {card['cyclic_sno_adapter_package_count']}",
        f"- Activation observer gates: {card['activation_observer_gate_count']}",
        f"- Activation observer family rows: {card['activation_observer_family_row_count']}",
        f"- Failed gate IDs: {', '.join(card['failed_gate_ids']) if card['failed_gate_ids'] else 'none indexed'}",
        "",
        "## Retrospective disposition",
        "",
    ]
    for row in card["retrospective_dispositions"]:
        gate_report = dict_value(row, "gate_report")
        frame = dict_value(row, "observer_frame")
        lines.append(
            "- "
            f"lineage=`{row.get('lineage_id')}`, "
            f"status=`{row.get('disposition_status')}`, "
            f"recorded_revision=`{row.get('model_revision')}`, "
            f"manifest_collision=`{row.get('manifest_id_collision')}`, "
            f"layers=`{frame.get('layer_indices', [])}`, "
            f"gate_report=`{gate_report.get('availability')}`, "
            f"failed_gates=`{', '.join(str(gate_id) for gate_id in gate_report.get('failed_gate_ids', [])) or 'none'}`, "
            f"aggregate_included=`{row.get('aggregate_conclusion_included')}`, "
            f"provenance_gaps=`{', '.join(str(gap) for gap in row.get('missing_or_invalid_confirmatory_provenance', [])) or 'none'}`"
        )
    if not card["retrospective_dispositions"]:
        lines.append("- none indexed")
    lines.extend([
        "",
        "## Structure recovery smoke reports",
        "",
    ])
    for report in card["structure_recovery_reports"]:
        best_metric = dict_value(report, "best_metric")
        lines.append(
            "- "
            f"`{report.get('prompt_set_id')}`: "
            f"passed=`{report.get('exploratory_gate_passed')}`, "
            f"best_layer=`{best_metric.get('layer_index')}`, "
            f"metric=`{best_metric.get('metric')}`, "
            f"spearman=`{best_metric.get('observed_spearman')}`"
        )
    if not card["structure_recovery_reports"]:
        lines.append("- none indexed")
    lines.extend(
        [
            "",
            "## Smoke suite summaries",
            "",
        ]
    )
    for suite in card["smoke_suite_summaries"]:
        lines.append(
            "- "
            f"`{suite.get('suite_id')}`: "
            f"passed=`{suite.get('passed')}`, "
            f"pairs=`{suite.get('pair_count')}`"
        )
    if not card["smoke_suite_summaries"]:
        lines.append("- none indexed")
    lines.extend(
        [
            "",
            "## Cyclic SNO adapter packages",
            "",
        ]
    )
    for package in card["cyclic_sno_adapter_packages"]:
        lines.append(
            "- "
            f"manifest=`{package.get('metric_bundle_manifest_id')}`: "
            f"validated=`{package.get('validated')}`, "
            f"adapters=`{package.get('adapter_count')}`, "
            f"prompt_sets=`{', '.join(str(prompt_set_id) for prompt_set_id in package.get('prompt_set_ids', []))}`, "
            f"metrics=`{', '.join(str(metric) for metric in package.get('metrics', []))}`"
        )
    if not card["cyclic_sno_adapter_packages"]:
        lines.append("- none indexed")
    lines.extend(
        [
            "",
            "## Activation observer gates",
            "",
        ]
    )
    for gate in card["activation_observer_gates"]:
        lines.append(
            "- "
            f"status=`{gate.get('overall_status')}`, "
            f"passed=`{gate.get('overall_passed')}`, "
            f"failed_gates=`{', '.join(str(gate_id) for gate_id in gate.get('failed_gate_ids', [])) or 'none'}`"
        )
    if not card["activation_observer_gates"]:
        lines.append("- none indexed")
    lines.extend(
        [
            "",
            "## Activation observer family readiness",
            "",
        ]
    )
    for row in card["activation_observer_family_rows"]:
        lines.append(
            "- "
            f"`{row.get('model_key')}`: "
            f"status=`{row.get('scale_up_status')}`, "
            f"gate_passed=`{row.get('gate_overall_passed')}`, "
            f"blocking_reasons=`{', '.join(str(reason) for reason in row.get('blocking_reasons', [])) or 'none'}`"
        )
    if not card["activation_observer_family_rows"]:
        lines.append("- none indexed")
    lines.extend([
        "",
        "## Prompt sets seen",
        "",
    ])
    lines.extend([f"- `{prompt_set_id}`" for prompt_set_id in card["prompt_set_ids_seen"]] or ["- none indexed"])
    lines.extend(["", "## Limitations", ""])
    lines.extend([f"- {limitation}" for limitation in card["limitations"]])
    return "\n".join(lines) + "\n"


def html_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return html.escape(", ".join(str(item) for item in value))
    return html.escape(str(value))


def html_table(headers: list[str], rows: list[list[Any]]) -> str:
    header_html = "".join(f"<th>{html_text(header)}</th>" for header in headers)
    if rows:
        body_html = "".join(
            "<tr>" + "".join(f"<td>{html_text(cell)}</td>" for cell in row) + "</tr>"
            for row in rows
        )
    else:
        body_html = f"<tr><td colspan=\"{len(headers)}\" class=\"empty\">No indexed metadata.</td></tr>"
    return f"<table><thead><tr>{header_html}</tr></thead><tbody>{body_html}</tbody></table>"


def html_status_pill(label: object, *, tone: str) -> str:
    safe_tone = tone if tone in {"ok", "warn", "bad", "muted"} else "muted"
    return f"<span class=\"pill {safe_tone}\">{html_text(label)}</span>"


def html_bar(label: object, value: float, *, tone: str = "ok", detail: object | None = None) -> str:
    clamped = max(0.0, min(1.0, value))
    safe_tone = tone if tone in {"ok", "warn", "bad", "muted"} else "muted"
    width = f"{clamped * 100:.1f}%"
    detail_text = html_text(detail if detail is not None else f"{clamped:.2f}")
    return (
        "<div class=\"bar-row\">"
        f"<span class=\"bar-label\">{html_text(label)}</span>"
        "<div class=\"bar-track\">"
        f"<div class=\"bar-fill {safe_tone}\" style=\"width:{width}\"></div>"
        "</div>"
        f"<span class=\"bar-detail\">{detail_text}</span>"
        "</div>"
    )


def dashboard_status_label(index: dict[str, Any]) -> str:
    summary = dict_value(index, "summary")
    failed_gate_count = int(summary.get("failed_gate_report_count") or 0)
    quarantined_count = int(summary.get("retrospective_quarantined_payload_count") or 0)
    aggregate_exclusion_count = int(summary.get("retrospective_aggregate_exclusion_count") or 0)
    if failed_gate_count or quarantined_count or aggregate_exclusion_count:
        return "claim_blocked"
    return "metadata_ready_needs_human_review"


def dashboard_operations_view(
    *,
    models: list[dict[str, Any]],
    payload_runs: list[dict[str, Any]],
    gate_reports: list[dict[str, Any]],
    structure_reports: list[dict[str, Any]],
    smoke_suites: list[dict[str, Any]],
    activation_observer_gates: list[dict[str, Any]],
    activation_observer_family_scale_ups: list[dict[str, Any]],
) -> str:
    checked_models = sum(1 for model in models if model.get("hf_snapshot_checked") is True)
    cached_models = sum(1 for model in models if model.get("hf_snapshot_exists") is True)
    cache_ratio = cached_models / checked_models if checked_models else 0.0
    failed_gate_count = sum(1 for report in gate_reports if report.get("overall_status") != "PASS")
    failed_activation_gate_count = sum(1 for gate in activation_observer_gates if gate.get("overall_passed") is not True)
    family_rows = [
        row
        for family in activation_observer_family_scale_ups
        for row in family.get("model_rows", [])
        if isinstance(row, dict)
    ]
    blocked_family_count = sum(1 for row in family_rows if row.get("scale_up_status") != "ready_for_family_scale_up_execution")
    suite_pass_count = sum(1 for suite in smoke_suites if suite.get("passed") is True)
    suite_ratio = suite_pass_count / len(smoke_suites) if smoke_suites else 0.0
    structure_pass_count = sum(1 for report in structure_reports if report.get("exploratory_gate_passed") is True)
    structure_ratio = structure_pass_count / len(structure_reports) if structure_reports else 0.0

    gate_items = [
        ("Benchmark gate reports", failed_gate_count, "bad" if failed_gate_count else "ok"),
        ("Activation observer gates", failed_activation_gate_count, "bad" if failed_activation_gate_count else "ok"),
        ("Family scale-up blockers", blocked_family_count, "warn" if blocked_family_count else "ok"),
    ]
    gate_health = "".join(
        "<div class=\"health-row\">"
        f"<span>{html_text(label)}</span>"
        f"{html_status_pill(str(count), tone=tone)}"
        "</div>"
        for label, count, tone in gate_items
    )

    model_cache = html_bar(
        "HF model cache",
        cache_ratio,
        tone="ok" if checked_models and cache_ratio == 1.0 else "warn",
        detail=f"{cached_models}/{checked_models}" if checked_models else "not checked in no-artifact-scan mode",
    )
    suite_coverage = html_bar("Smoke suite pass coverage", suite_ratio, tone="ok" if suite_ratio == 1.0 else "warn", detail=f"{suite_pass_count}/{len(smoke_suites)}")
    structure_coverage = html_bar("Structure report pass coverage", structure_ratio, tone="ok" if structure_ratio == 1.0 else "warn", detail=f"{structure_pass_count}/{len(structure_reports)}")
    run_pills = "".join(
        html_status_pill(run.get("model_key") or run.get("run_id"), tone="ok" if run.get("raw_payloads_in_git") is False else "bad")
        for run in payload_runs[:12]
    ) or html_status_pill("no payload runs indexed", tone="muted")

    structure_bars = "".join(
        html_bar(
            report.get("prompt_set_id"),
            (float(dict_value(report, "best_metric").get("observed_spearman") or 0.0) + 1.0) / 2.0,
            tone="ok" if report.get("exploratory_gate_passed") is True else "warn",
            detail=dict_value(report, "best_metric").get("observed_spearman"),
        )
        for report in structure_reports[:10]
    ) or "<p class=\"empty-note\">No structure reports indexed yet.</p>"

    family_blockers = "".join(
        "<div class=\"blocker-row\">"
        f"<strong>{html_text(row.get('model_key'))}</strong>"
        f"{html_status_pill(row.get('scale_up_status'), tone='ok' if row.get('scale_up_status') == 'ready_for_family_scale_up_execution' else 'warn')}"
        f"<span>{html_text(row.get('blocking_reasons', []))}</span>"
        "</div>"
        for row in family_rows[:12]
    ) or "<p class=\"empty-note\">No activation observer family rows indexed yet.</p>"

    return f"""
  <section class="section ops-panel"><h2>Experiment operations view</h2>
    <div class="viz-grid">
      <section class="viz-card"><h3>Gate health</h3>{gate_health}</section>
      <section class="viz-card"><h3>Run coverage</h3>{model_cache}{suite_coverage}{structure_coverage}<div class="pill-row">{run_pills}</div></section>
      <section class="viz-card"><h3>Structure signal</h3>{structure_bars}</section>
      <section class="viz-card"><h3>Scale-up blockers</h3>{family_blockers}</section>
    </div>
  </section>
"""


def dashboard_html(index: dict[str, Any]) -> str:
    summary = dict_value(index, "summary")
    models = [model for model in index.get("models", []) if isinstance(model, dict)]
    payload_runs = [run for run in index.get("payload_runs", []) if isinstance(run, dict)]
    gate_reports = [report for report in index.get("gate_reports", []) if isinstance(report, dict)]
    family_diagnostics = [diagnostic for diagnostic in index.get("family_diagnostics", []) if isinstance(diagnostic, dict)]
    behavior_diagnostics = [diagnostic for diagnostic in index.get("behavior_diagnostics", []) if isinstance(diagnostic, dict)]
    structure_reports = [report for report in index.get("structure_recovery_reports", []) if isinstance(report, dict)]
    smoke_suites = [suite for suite in index.get("smoke_suite_summaries", []) if isinstance(suite, dict)]
    replay_sensitivity_packages = [package for package in index.get("mfkan_replay_sensitivity_packages", []) if isinstance(package, dict)]
    activation_extraction_reports = [report for report in index.get("activation_extraction_reports", []) if isinstance(report, dict)]
    cyclic_sno_adapter_packages = [package for package in index.get("cyclic_sno_adapter_packages", []) if isinstance(package, dict)]
    activation_observer_gates = [gate for gate in index.get("activation_observer_gates", []) if isinstance(gate, dict)]
    activation_observer_family_scale_ups = [family for family in index.get("activation_observer_family_scale_ups", []) if isinstance(family, dict)]
    retrospective_matrices = [
        matrix
        for matrix in index.get("retrospective_family_disposition_matrices", [])
        if isinstance(matrix, dict)
    ]
    retrospective_rows = [
        row
        for matrix in retrospective_matrices
        for row in matrix.get("rows", [])
        if isinstance(row, dict)
    ]
    prompt_sets = [prompt_set for prompt_set in index.get("prompt_sets", []) if isinstance(prompt_set, dict)]
    wandb_runs = [run for run in index.get("wandb_offline_runs", []) if isinstance(run, dict)]
    family_rows = [
        [
            family.get("prompt_set_id"),
            family.get("role"),
            family.get("structure_type"),
            family.get("adjacency_auc"),
            family.get("edge_recall_at_edge_count"),
            family.get("topology_signature_passed"),
            family.get("diagnostic_flags", []),
        ]
        for diagnostic in family_diagnostics
        for family in diagnostic.get("families", [])
        if isinstance(family, dict)
    ]
    behavior_rows = [
        [
            family.get("prompt_set_id"),
            family.get("role"),
            family.get("operation_type"),
            family.get("evaluated_prompt_count"),
            family.get("top1_hit_rate"),
            family.get("top3_hit_rate"),
            family.get("top5_hit_rate"),
        ]
        for diagnostic in behavior_diagnostics
        for family in diagnostic.get("families", [])
        if isinstance(family, dict)
    ]
    structure_rows = [
        [
            report.get("run_id"),
            report.get("model_key"),
            report.get("prompt_set_id"),
            report.get("structure_type"),
            report.get("exploratory_gate_passed"),
            dict_value(report, "best_metric").get("layer_index"),
            dict_value(report, "best_metric").get("metric"),
            dict_value(report, "best_metric").get("observed_spearman"),
        ]
        for report in structure_reports
    ]
    suite_rows = [
        [suite.get("suite_id"), suite.get("model_keys", []), suite.get("passed"), suite.get("pair_count")]
        for suite in smoke_suites
    ]
    replay_sensitivity_rows = [
        [
            package.get("validation_valid"),
            package.get("source_report_schema_version"),
            package.get("claim_classification"),
            dict_value(dict_value(package, "files"), "summary").get("path"),
        ]
        for package in replay_sensitivity_packages
    ]
    activation_extraction_rows = [
        [
            report.get("report_id"),
            report.get("source_contract_id"),
            report.get("summary_row_count"),
            report.get("feature_family_count"),
            dict_value(report, "payload_boundary").get("raw_tensor_values_rendered"),
            dict_value(report, "payload_boundary").get("behavior_tokens_rendered"),
            report.get("claim_classification"),
        ]
        for report in activation_extraction_reports
    ]
    cyclic_sno_adapter_rows = [
        [
            package.get("metric_bundle_manifest_id"),
            package.get("validated"),
            package.get("adapter_count"),
            package.get("validated_adapter_count"),
            package.get("prompt_set_ids", []),
            package.get("metrics", []),
            package.get("claim_classification"),
        ]
        for package in cyclic_sno_adapter_packages
    ]
    activation_observer_gate_rows = [
        [
            gate.get("overall_status"),
            gate.get("overall_passed"),
            gate.get("passed_gate_count"),
            gate.get("failed_gate_count"),
            gate.get("failed_gate_ids", []),
            gate.get("next_allowed_step"),
            gate.get("claim_classification"),
        ]
        for gate in activation_observer_gates
    ]
    activation_observer_family_rows = [
        [
            row.get("model_key"),
            row.get("readiness"),
            row.get("snapshot_present"),
            row.get("gate_present"),
            row.get("gate_overall_passed"),
            row.get("scale_up_status"),
            row.get("blocking_reasons", []),
        ]
        for family in activation_observer_family_scale_ups
        for row in family.get("model_rows", [])
        if isinstance(row, dict)
    ]
    retrospective_disposition_rows = [
        [
            row.get("model_key"),
            row.get("lineage_id"),
            row.get("disposition_status"),
            row.get("manifest_id_collision"),
            dict_value(row, "observer_frame").get("layer_indices", []),
            row.get("missing_or_invalid_confirmatory_provenance", []),
            dict_value(row, "gate_report").get("availability"),
            dict_value(row, "gate_report").get("overall_status"),
            dict_value(row, "gate_report").get("failed_gate_ids", []),
            row.get("aggregate_conclusion_included"),
        ]
        for row in retrospective_rows
    ]
    summary_cards = [
        ("Models", summary.get("model_count", len(models))),
        ("Prompt sets", summary.get("prompt_set_count", len(prompt_sets))),
        ("Payload runs", summary.get("payload_run_count", len(payload_runs))),
        ("Gate reports", summary.get("gate_report_count", len(gate_reports))),
        ("Failed gate reports", summary.get("failed_gate_report_count", 0)),
        ("Family diagnostics", summary.get("family_diagnostic_count", len(family_diagnostics))),
        ("Behavior diagnostics", summary.get("behavior_diagnostic_count", len(behavior_diagnostics))),
        ("Structure smoke reports", summary.get("structure_recovery_report_count", len(structure_reports))),
        ("Smoke suite summaries", summary.get("smoke_suite_summary_count", len(smoke_suites))),
        ("MFKAN replay sensitivity packages", summary.get("mfkan_replay_sensitivity_package_count", len(replay_sensitivity_packages))),
        ("Activation extraction reports", summary.get("activation_extraction_report_count", len(activation_extraction_reports))),
        ("Cyclic SNO adapter packages", summary.get("cyclic_sno_adapter_package_count", len(cyclic_sno_adapter_packages))),
        ("Activation observer gates", summary.get("activation_observer_gate_count", len(activation_observer_gates))),
        ("Failed activation observer gates", summary.get("failed_activation_observer_gate_count", 0)),
        ("Blocked activation family models", summary.get("blocked_activation_observer_family_model_count", 0)),
        ("Retrospective quarantines", summary.get("retrospective_quarantined_payload_count", 0)),
        ("Manifest collisions", summary.get("retrospective_manifest_collision_payload_count", 0)),
        ("Aggregate exclusions", summary.get("retrospective_aggregate_exclusion_count", 0)),
        ("Historical failed reports", summary.get("retrospective_historical_failed_gate_report_count", 0)),
        ("W&B offline runs", summary.get("wandb_offline_run_count", len(wandb_runs))),
    ]
    cards_html = "".join(
        f"<section class=\"metric\"><span>{html_text(label)}</span><strong>{html_text(value)}</strong></section>"
        for label, value in summary_cards
    )
    claim_classification = html_text(DASHBOARD_CLAIM_CLASSIFICATION)
    readiness = html_text(dashboard_status_label(index))
    created_at = html_text(index.get("created_at"))
    models_table = html_table(
        ["Model", "Family", "Role", "Revision", "HF snapshot"],
        [
            [
                model.get("model_key"),
                model.get("family"),
                model.get("role"),
                model.get("revision"),
                model.get("hf_snapshot_exists")
                if model.get("hf_snapshot_checked") is True
                else "not checked",
            ]
            for model in models
        ],
    )
    runs_table = html_table(
        ["Run", "Benchmark", "Model", "Device", "Prompt sets", "Activations", "Behavior rows", "W&B mode"],
        [
            [
                run.get("run_id"),
                run.get("benchmark_id"),
                run.get("model_key"),
                run.get("device"),
                run.get("prompt_set_count"),
                run.get("activation_tensor_count"),
                run.get("behavior_row_count"),
                dict_value(run, "wandb").get("mode"),
            ]
            for run in payload_runs
        ],
    )
    gates_table = html_table(
        ["Gate report", "Benchmark", "Overall", "Failing gates", "Claim class"],
        [
            [
                report.get("gate_report_id"),
                report.get("benchmark_id"),
                report.get("overall_status"),
                report.get("failing_gate_ids", []),
                report.get("claim_classification"),
            ]
            for report in gate_reports
        ],
    )
    family_table = html_table(
        ["Prompt set", "Role", "Structure", "Adjacency AUC", "Recall@E", "Topology signature", "Flags"], family_rows
    )
    behavior_table = html_table(
        ["Prompt set", "Role", "Operation", "Prompts", "Top-1", "Top-3", "Top-5"], behavior_rows
    )
    structure_table = html_table(
        ["Run", "Model", "Prompt set", "Structure", "Passed", "Best layer", "Metric", "Spearman"], structure_rows
    )
    suite_table = html_table(["Suite", "Models", "Passed", "Pairs"], suite_rows)
    replay_sensitivity_table = html_table(["Validation valid", "Source schema", "Claim class", "Summary file"], replay_sensitivity_rows)
    activation_extraction_table = html_table(
        ["Report", "Contract", "Rows", "Feature families", "Raw tensors rendered", "Behavior choices rendered", "Claim class"],
        activation_extraction_rows,
    )
    cyclic_sno_adapter_table = html_table(
        ["Metric bundle manifest", "Validated", "Adapters", "Validated adapters", "Prompt sets", "Metrics", "Claim class"],
        cyclic_sno_adapter_rows,
    )
    activation_observer_gate_table = html_table(
        ["Overall status", "Passed", "Passed gates", "Failed gates", "Failed gate IDs", "Next step", "Claim class"],
        activation_observer_gate_rows,
    )
    activation_observer_family_table = html_table(
        ["Model", "Readiness", "Snapshot", "Gate present", "Gate passed", "Scale-up status", "Blocking reasons"],
        activation_observer_family_rows,
    )
    retrospective_disposition_table = html_table(
        [
            "Model",
            "Lineage",
            "Disposition",
            "Manifest collision",
            "Layers",
            "Provenance gaps",
            "Gate report",
            "Overall",
            "Failed gates",
            "Aggregate included",
        ],
        retrospective_disposition_rows,
    )
    operations_view = dashboard_operations_view(
        models=models,
        payload_runs=payload_runs,
        gate_reports=gate_reports,
        structure_reports=structure_reports,
        smoke_suites=smoke_suites,
        activation_observer_gates=activation_observer_gates,
        activation_observer_family_scale_ups=activation_observer_family_scale_ups,
    )
    prompt_table = html_table(
        ["Prompt set", "Topology", "Structure", "Prompts", "Operation", "Evidence class"],
        [
            [
                prompt_set.get("prompt_set_id"),
                prompt_set.get("ground_truth_topology"),
                prompt_set.get("structure_type"),
                prompt_set.get("prompt_count"),
                prompt_set.get("operation_type"),
                prompt_set.get("evidence_class"),
            ]
            for prompt_set in prompt_sets
        ],
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Neural Geometry Local Lab Dashboard</title>
  <style>
    :root {{ color-scheme: dark; --bg: #080b10; --panel: #101722; --panel2: #172232; --text: #edf3ff; --muted: #9aa8bd; --line: #26364d; --accent: #88d8ff; --ok: #6ee7b7; --warn: #ffd166; --bad: #ff6b6b; }}
    body {{ margin: 0; background: radial-gradient(circle at 20% 0%, #172033 0%, var(--bg) 35%); color: var(--text); font: 14px/1.5 ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    main {{ max-width: 1200px; margin: 0 auto; padding: 32px 20px 56px; }}
    header {{ border: 1px solid var(--line); background: rgba(16, 23, 34, 0.92); border-radius: 18px; padding: 24px; box-shadow: 0 24px 80px rgba(0,0,0,.35); }}
    h1 {{ margin: 0 0 8px; font-size: 30px; letter-spacing: -0.03em; }}
    h2 {{ margin: 30px 0 12px; font-size: 18px; }}
    h3 {{ margin: 0 0 12px; font-size: 14px; color: #d9e8ff; text-transform: uppercase; letter-spacing: .08em; }}
    .banner {{ margin-top: 16px; padding: 14px 16px; border: 1px solid rgba(255,209,102,.45); border-radius: 14px; background: rgba(255,209,102,.08); color: var(--warn); }}
    .meta {{ color: var(--muted); display: flex; gap: 18px; flex-wrap: wrap; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 18px 0 8px; }}
    .metric {{ background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 14px; }}
    .metric span {{ color: var(--muted); display: block; font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }}
    .metric strong {{ display: block; margin-top: 6px; font-size: 26px; color: var(--accent); }}
    table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
    th {{ background: var(--panel2); color: #c8d7ef; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }}
    td {{ color: #e3ebf8; }}
    tr:last-child td {{ border-bottom: 0; }}
    .empty {{ color: var(--muted); font-style: italic; }}
    .section {{ margin-top: 26px; }}
    .viz-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
    .viz-card {{ background: linear-gradient(180deg, rgba(23,34,50,.96), rgba(16,23,34,.96)); border: 1px solid var(--line); border-radius: 16px; padding: 16px; box-shadow: inset 0 1px 0 rgba(255,255,255,.04); }}
    .health-row, .blocker-row {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 8px 0; border-bottom: 1px solid rgba(38,54,77,.65); }}
    .health-row:last-child, .blocker-row:last-child {{ border-bottom: 0; }}
    .blocker-row {{ align-items: flex-start; flex-direction: column; }}
    .pill-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }}
    .pill {{ display: inline-flex; align-items: center; border-radius: 999px; padding: 3px 9px; font-size: 12px; border: 1px solid rgba(255,255,255,.12); background: rgba(255,255,255,.06); color: var(--text); }}
    .pill.ok {{ color: var(--ok); border-color: rgba(110,231,183,.35); background: rgba(110,231,183,.08); }}
    .pill.warn {{ color: var(--warn); border-color: rgba(255,209,102,.35); background: rgba(255,209,102,.08); }}
    .pill.bad {{ color: var(--bad); border-color: rgba(255,107,107,.35); background: rgba(255,107,107,.08); }}
    .pill.muted {{ color: var(--muted); }}
    .bar-row {{ display: grid; grid-template-columns: minmax(90px, 1fr) 2fr minmax(48px, auto); gap: 10px; align-items: center; margin: 10px 0; }}
    .bar-label, .bar-detail, .empty-note {{ color: var(--muted); font-size: 12px; }}
    .bar-track {{ height: 10px; background: rgba(8,11,16,.85); border: 1px solid rgba(38,54,77,.8); border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 999px; background: var(--accent); }}
    .bar-fill.ok {{ background: linear-gradient(90deg, #2dd4bf, var(--ok)); }}
    .bar-fill.warn {{ background: linear-gradient(90deg, #f59e0b, var(--warn)); }}
    .bar-fill.bad {{ background: linear-gradient(90deg, #ef4444, var(--bad)); }}
    .bar-fill.muted {{ background: #64748b; }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>Neural Geometry Local Lab Dashboard</h1>
    <div class="meta">
      <span>Schema: {html_text(DASHBOARD_SCHEMA_VERSION)}</span>
      <span>Evidence: {html_text(DASHBOARD_EVIDENCE_CLASS)}</span>
      <span>Claim: {claim_classification}</span>
      <span>Readiness: {readiness}</span>
      <span>Index created: {created_at}</span>
    </div>
    <div class="banner">Metadata-only observer frame. This dashboard does not render prompts, logits, activations, hidden states, tensors, top-token rows, metric arrays, W&amp;B internals, or model weights, and it does not upgrade benchmark or steering claims.</div>
  </header>
  <div class="cards">{cards_html}</div>
  {operations_view}
  <section class="section"><h2>Models</h2>{models_table}</section>
  <section class="section"><h2>Payload runs</h2>{runs_table}</section>
  <section class="section"><h2>Gate reports</h2>{gates_table}</section>
  <section class="section"><h2>Stage 1 retrospective dispositions</h2>{retrospective_disposition_table}</section>
  <section class="section"><h2>Family diagnostics</h2>{family_table}</section>
  <section class="section"><h2>Behavior diagnostics</h2>{behavior_table}</section>
  <section class="section"><h2>Structure recovery smoke reports</h2>{structure_table}</section>
  <section class="section"><h2>Smoke suite summaries</h2>{suite_table}</section>
  <section class="section"><h2>MFKAN replay sensitivity packages</h2>{replay_sensitivity_table}</section>
  <section class="section"><h2>Activation extraction reports</h2>{activation_extraction_table}</section>
  <section class="section"><h2>Cyclic SNO adapter packages</h2>{cyclic_sno_adapter_table}</section>
  <section class="section"><h2>Activation observer gates</h2>{activation_observer_gate_table}</section>
  <section class="section"><h2>Activation observer family readiness</h2>{activation_observer_family_table}</section>
  <section class="section"><h2>Prompt sets</h2>{prompt_table}</section>
</main>
</body>
</html>
"""


def failing_gate_ids_from_index(index: dict[str, Any]) -> list[str]:
    reports = [report for report in index.get("gate_reports", []) if isinstance(report, dict)]
    retrospective_rows = [
        row
        for matrix in index.get("retrospective_family_disposition_matrices", [])
        if isinstance(matrix, dict)
        for row in matrix.get("rows", [])
        if isinstance(row, dict)
    ]
    return sorted(
        {
            str(gate_id)
            for report in reports
            for gate_id in report.get("failing_gate_ids", [])
            if gate_id
        }
        | {
            str(gate_id)
            for row in retrospective_rows
            for gate_id in dict_value(row, "gate_report").get("failed_gate_ids", [])
            if gate_id
        }
    )


def retrospective_disposition_markers_from_index(index: dict[str, Any]) -> list[str]:
    markers: set[str] = set()
    for matrix in index.get("retrospective_family_disposition_matrices", []):
        if not isinstance(matrix, dict):
            continue
        for row in matrix.get("rows", []):
            if not isinstance(row, dict):
                continue
            for value in (
                row.get("model_key"),
                row.get("lineage_id"),
                row.get("disposition_status"),
                dict_value(row, "gate_report").get("availability"),
            ):
                if value:
                    markers.add(str(value))
    return sorted(markers)


def activation_observer_blockers_from_index(index: dict[str, Any]) -> list[str]:
    blockers: set[str] = set()
    for gate in index.get("activation_observer_gates", []):
        if not isinstance(gate, dict):
            continue
        blockers.update(str(gate_id) for gate_id in gate.get("failed_gate_ids", []) if gate_id)
        if gate.get("overall_status") and gate.get("overall_passed") is not True:
            blockers.add(str(gate.get("overall_status")))
    for family in index.get("activation_observer_family_scale_ups", []):
        if not isinstance(family, dict):
            continue
        for row in family.get("model_rows", []):
            if not isinstance(row, dict):
                continue
            status = row.get("scale_up_status")
            if status and status != "ready_for_family_scale_up_execution":
                blockers.add(str(status))
            blockers.update(str(reason) for reason in row.get("blocking_reasons", []) if reason)
    return sorted(blockers)


def validate_dashboard_content(content: str, *, index: dict[str, Any] | None = None) -> dict[str, Any]:
    lower_content = content.lower()
    missing_required = [text for text in REQUIRED_DASHBOARD_SUBSTRINGS if text not in content]
    readiness_present = sorted(label for label in REQUIRED_DASHBOARD_READINESS_LABELS if label in content)
    prohibited_present = [text for text in PROHIBITED_DASHBOARD_SUBSTRINGS if text in lower_content]
    missing_failed_gates: list[str] = []
    missing_activation_observer_blockers: list[str] = []
    missing_retrospective_disposition_markers: list[str] = []
    if index is not None:
        missing_failed_gates = [gate_id for gate_id in failing_gate_ids_from_index(index) if gate_id not in content]
        missing_activation_observer_blockers = [
            blocker for blocker in activation_observer_blockers_from_index(index) if blocker not in content
        ]
        missing_retrospective_disposition_markers = [
            marker for marker in retrospective_disposition_markers_from_index(index) if marker not in content
        ]
    errors: list[str] = []
    if missing_required:
        errors.append("missing_required_dashboard_text")
    if not readiness_present:
        errors.append("missing_readiness_label")
    if prohibited_present:
        errors.append("prohibited_raw_or_claim_text_present")
    if missing_failed_gates:
        errors.append("failed_gates_not_visible")
    if missing_activation_observer_blockers:
        errors.append("activation_observer_blockers_not_visible")
    if missing_retrospective_disposition_markers:
        errors.append("retrospective_disposition_markers_not_visible")
    if index is not None and content != dashboard_html(index):
        errors.append("dashboard_content_mismatch")
    return {
        "schema_version": DASHBOARD_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "LOCAL_LAB_DASHBOARD_VALIDATION",
        "claim_classification": "dashboard_validation_not_benchmark_claim",
        "valid": not errors,
        "errors": errors,
        "missing_required_substrings": missing_required,
        "readiness_labels_present": readiness_present,
        "prohibited_substrings_present": prohibited_present,
        "missing_failed_gate_ids": missing_failed_gates,
        "missing_activation_observer_blockers": missing_activation_observer_blockers,
        "missing_retrospective_disposition_markers": missing_retrospective_disposition_markers,
        "limitations": [
            "dashboard validation checks exact index-derived HTML binding, claim boundaries, and raw-payload leak markers",
            "does not validate SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, steering safety, or production readiness",
        ],
    }


def validate_dashboard_file(path: Path, *, index_path: Path | None = None) -> dict[str, Any]:
    content = path.read_text()
    index = read_json(index_path) if index_path is not None else None
    report = validate_dashboard_content(content, index=index)
    report["dashboard"] = str(path.resolve())
    report["index"] = str(index_path.resolve()) if index_path is not None else None
    return report


def safe_model_card_filename(model_key: str) -> str:
    safe = "".join(character if character.isalnum() or character in {"-", "_"} else "_" for character in model_key)
    return f"{safe}_model_card.md"


def build_lab_report_package(
    *,
    repo_root: Path,
    output_dir: Path,
    scan_roots: list[Path] | None = None,
    lab_root: Path | None = None,
    hf_hub_cache: Path | None = None,
    wandb_dir: Path | None = None,
    run_root: Path | None = None,
    model_keys: list[str] | None = None,
    family_disposition_matrix_path: Path | None = None,
    artifact_scan_enabled: bool = True,
) -> dict[str, Any]:
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("report package output directory must be absent or empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_card_dir = output_dir / "model_cards"
    model_card_dir.mkdir(parents=True, exist_ok=True)
    index = build_lab_index(
        repo_root=repo_root,
        scan_roots=scan_roots,
        lab_root=lab_root,
        hf_hub_cache=hf_hub_cache,
        wandb_dir=wandb_dir,
        run_root=run_root,
        family_disposition_matrix_path=family_disposition_matrix_path,
        artifact_scan_enabled=artifact_scan_enabled,
    )
    index_path = output_dir / "lab_index.json"
    dashboard_path = output_dir / "dashboard.html"
    validation_path = output_dir / "dashboard_validation.json"
    write_json(index_path, index)
    dashboard_path.write_text(dashboard_html(index))
    dashboard_validation = validate_dashboard_file(dashboard_path, index_path=index_path)
    write_json(validation_path, dashboard_validation)
    retrospective_model_keys = sorted(
        {
            str(row.get("model_key"))
            for matrix in index.get("retrospective_family_disposition_matrices", [])
            if isinstance(matrix, dict)
            for row in matrix.get("rows", [])
            if isinstance(row, dict) and row.get("model_key")
        }
    )
    selected_model_keys = model_keys or (
        retrospective_model_keys
        or [
            str(model.get("model_key"))
            for model in index.get("models", [])
            if isinstance(model, dict) and model.get("model_key")
        ]
    )
    if retrospective_model_keys and (
        len(selected_model_keys) != len(set(selected_model_keys))
        or set(selected_model_keys) != set(retrospective_model_keys)
    ):
        raise ValueError("retrospective report package must include exactly one card for every matrix model")
    model_cards = []
    for model_key in selected_model_keys:
        card = model_card_from_index(index, model_key=model_key)
        card_path = model_card_dir / safe_model_card_filename(model_key)
        card_path.write_text(model_card_markdown(card))
        model_cards.append(
            {
                "model_key": model_key,
                "path": str(card_path),
                "claim_classification": card.get("claim_classification"),
                "readiness_label": card.get("readiness_label"),
                "failed_gate_ids": card.get("failed_gate_ids", []),
            }
        )
    manifest = {
        "schema_version": REPORT_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": REPORT_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": REPORT_PACKAGE_CLAIM_CLASSIFICATION,
        "output_dir": str(output_dir.resolve()),
        "raw_payload_content_packaged": False,
        "artifact_scan_enabled": artifact_scan_enabled,
        "index": str(index_path),
        "dashboard": str(dashboard_path),
        "dashboard_validation": str(validation_path),
        "dashboard_valid": dashboard_validation.get("valid"),
        "model_cards": model_cards,
        "summary": index.get("summary", {}),
        "limitations": list(REPORT_PACKAGE_LIMITATIONS),
    }
    manifest_path = output_dir / "report_package_manifest.json"
    manifest["manifest"] = str(manifest_path)
    write_json(manifest_path, manifest)
    return manifest


def validate_model_card_content(content: str, *, expected_content: str | None = None) -> dict[str, Any]:
    lower_content = content.lower()
    missing_required = [text for text in REQUIRED_MODEL_CARD_SUBSTRINGS if text not in content]
    prohibited_present = [text for text in PROHIBITED_DASHBOARD_SUBSTRINGS if text in lower_content]
    errors: list[str] = []
    if missing_required:
        errors.append("missing_required_model_card_text")
    if prohibited_present:
        errors.append("prohibited_raw_or_claim_text_present")
    if expected_content is not None and content != expected_content:
        errors.append("model_card_content_mismatch")
    return {
        "valid": not errors,
        "errors": errors,
        "missing_required_substrings": missing_required,
        "prohibited_substrings_present": prohibited_present,
    }


def validate_lab_report_package(report_dir: Path) -> dict[str, Any]:
    if report_dir.is_symlink() or (
        report_dir.exists() and any(path.is_symlink() for path in report_dir.rglob("*"))
    ):
        return {
            "schema_version": REPORT_PACKAGE_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "LOCAL_LAB_REPORT_PACKAGE_VALIDATION",
            "claim_classification": "report_package_validation_not_benchmark_claim",
            "report_dir": str(report_dir.resolve()),
            "valid": False,
            "errors": ["unsafe_report_package_symlink"],
        }
    manifest_path = report_dir / "report_package_manifest.json"
    errors: list[str] = []
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return {
            "schema_version": REPORT_PACKAGE_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "LOCAL_LAB_REPORT_PACKAGE_VALIDATION",
            "claim_classification": "report_package_validation_not_benchmark_claim",
            "report_dir": str(report_dir.resolve()),
            "valid": False,
            "errors": ["missing_or_unsafe_report_package_manifest"],
        }
    manifest = read_json(manifest_path)
    if manifest is None:
        return {
            "schema_version": REPORT_PACKAGE_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "LOCAL_LAB_REPORT_PACKAGE_VALIDATION",
            "claim_classification": "report_package_validation_not_benchmark_claim",
            "report_dir": str(report_dir.resolve()),
            "valid": False,
            "errors": ["invalid_report_package_manifest_json"],
        }
    if set(manifest) != REPORT_PACKAGE_MANIFEST_KEYS:
        errors.append("report_package_manifest_shape_mismatch")
    if prohibited_metadata_keys(manifest):
        errors.append("prohibited_metadata_keys_in_manifest")
    if manifest.get("schema_version") != REPORT_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_report_package_schema_version")
    if manifest.get("evidence_class") != REPORT_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_report_package_evidence_class")
    if manifest.get("claim_classification") != REPORT_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_report_package_claim_classification")
    if not valid_utc_timestamp(manifest.get("created_at")):
        errors.append("invalid_report_package_created_at")
    if manifest.get("raw_payload_content_packaged") is not False:
        errors.append("raw_payload_content_packaged_not_false")
    if not isinstance(manifest.get("artifact_scan_enabled"), bool):
        errors.append("invalid_report_package_artifact_scan_flag")
    if manifest.get("limitations") != REPORT_PACKAGE_LIMITATIONS:
        errors.append("invalid_report_package_limitations")
    manifest_summary = dict_value(manifest, "summary")
    if (
        int(manifest_summary.get("retrospective_family_disposition_matrix_count") or 0) > 0
        and manifest.get("artifact_scan_enabled") is not False
    ):
        errors.append("retrospective_report_package_must_disable_artifact_scan")
    if manifest.get("dashboard_valid") is not True:
        errors.append("dashboard_not_valid")
    if not isinstance(manifest.get("output_dir"), str) or Path(manifest["output_dir"]).resolve() != report_dir.resolve():
        errors.append("invalid_report_package_output_dir")
    if not isinstance(manifest.get("manifest"), str) or Path(manifest["manifest"]).resolve() != manifest_path.resolve():
        errors.append("invalid_report_package_manifest_path")
    declared_paths = {
        "index": manifest.get("index"),
        "dashboard": manifest.get("dashboard"),
        "dashboard_validation": manifest.get("dashboard_validation"),
    }
    expected_paths = {
        "index": report_dir / "lab_index.json",
        "dashboard": report_dir / "dashboard.html",
        "dashboard_validation": report_dir / "dashboard_validation.json",
    }
    for name, value in declared_paths.items():
        if not isinstance(value, str) or Path(value).resolve() != expected_paths[name].resolve():
            errors.append(f"invalid_{name}_path")
    required_paths = expected_paths
    missing_files = [
        name
        for name, path in required_paths.items()
        if not path.is_file() or path.is_symlink()
    ]
    if missing_files:
        errors.append("missing_required_report_files")
    index: dict[str, Any] | None = None
    if required_paths["index"].is_file() and not required_paths["index"].is_symlink():
        index = read_json(required_paths["index"])
        if index is None:
            errors.append("invalid_lab_index_json")
        else:
            if prohibited_metadata_keys(index):
                errors.append("prohibited_metadata_keys_in_index")
            if index.get("schema_version") != LAB_INDEX_SCHEMA_VERSION:
                errors.append("invalid_lab_index_schema_version")
            if index.get("evidence_class") != LAB_INDEX_EVIDENCE_CLASS:
                errors.append("invalid_lab_index_evidence_class")
            if index.get("claim_classification") != LAB_INDEX_CLAIM_CLASSIFICATION:
                errors.append("invalid_lab_index_claim_classification")
            if not valid_utc_timestamp(index.get("created_at")):
                errors.append("invalid_lab_index_created_at")
            if index.get("raw_payload_content_indexed") is not False:
                errors.append("raw_payload_content_indexed_not_false")
            if manifest_summary != dict_value(index, "summary"):
                errors.append("manifest_summary_mismatch")
            if manifest.get("artifact_scan_enabled") is not index.get("artifact_scan_enabled"):
                errors.append("manifest_artifact_scan_mismatch")
            retrospective_matrices = index.get("retrospective_family_disposition_matrices", [])
            if not isinstance(retrospective_matrices, list):
                retrospective_matrices = []
                errors.append("invalid_indexed_retrospective_matrices")
            if index.get("artifact_scan_enabled") is False:
                if len(retrospective_matrices) != 1:
                    errors.append("retrospective_package_requires_exactly_one_matrix")
                if index.get("scan_roots") != []:
                    errors.append("retrospective_index_must_disable_all_artifact_scans")
            elif retrospective_matrices:
                errors.append("artifact_scan_index_must_not_include_retrospective_matrix")
            canonical_matrix_source_path: Path | None = None
            canonical_matrix_source_payload: dict[str, Any] | None = None
            for matrix in retrospective_matrices:
                if not isinstance(matrix, dict):
                    errors.append("invalid_indexed_retrospective_matrix")
                    continue
                if matrix.get("canonical_sha256") != STAGE1_FAMILY_MATRIX_CANONICAL_SHA256:
                    errors.append("indexed_retrospective_matrix_digest_mismatch")
                source_path_value = matrix.get("path")
                declared_matrix_source = Path(source_path_value) if isinstance(source_path_value, str) else None
                matrix_source_path = declared_matrix_source.resolve() if declared_matrix_source else None
                expected_matrix_source = (
                    Path(str(index.get("repo_root"))).resolve() / DEFAULT_FAMILY_DISPOSITION_PATH
                ).resolve()
                if (
                    matrix_source_path is None
                    or matrix_source_path != expected_matrix_source
                    or declared_matrix_source is None
                    or declared_matrix_source.is_symlink()
                    or expected_matrix_source.is_symlink()
                ):
                    errors.append("invalid_retrospective_matrix_source_path")
                    source_payload = None
                else:
                    source_payload = read_json(matrix_source_path) if matrix_source_path.is_file() else None
                if (
                    source_payload is None
                    or canonical_json_sha256(source_payload) != STAGE1_FAMILY_MATRIX_CANONICAL_SHA256
                ):
                    errors.append("retrospective_matrix_source_digest_mismatch")
                elif matrix != index_retrospective_family_disposition_matrix(matrix_source_path, source_payload):
                    errors.append("indexed_retrospective_matrix_source_mismatch")
                else:
                    canonical_matrix_source_path = matrix_source_path
                    canonical_matrix_source_payload = source_payload
            if (
                len(retrospective_matrices) == 1
                and canonical_matrix_source_path is not None
                and canonical_matrix_source_payload is not None
            ):
                try:
                    expected_index = build_lab_index(
                        repo_root=Path(str(index.get("repo_root"))).resolve(),
                        lab_root=Path(str(index.get("lab_root"))).resolve(),
                        hf_hub_cache=Path(str(index.get("hf_hub_cache"))).resolve(),
                        wandb_dir=Path(str(index.get("wandb_dir"))).resolve(),
                        run_root=Path(str(index.get("run_root"))).resolve(),
                        family_disposition_matrix_path=canonical_matrix_source_path,
                        artifact_scan_enabled=False,
                    )
                except (KeyError, OSError, ValueError):
                    errors.append("retrospective_index_rebuild_failed")
                else:
                    expected_index["created_at"] = index.get("created_at")
                    if index != expected_index:
                        errors.append("retrospective_index_content_mismatch")
    dashboard_validation_report: dict[str, Any] | None = None
    if required_paths["dashboard"].is_file() and not required_paths["dashboard"].is_symlink():
        index_path = required_paths["index"]
        dashboard_validation_report = validate_dashboard_file(
            required_paths["dashboard"],
            index_path=index_path if index_path.is_file() and not index_path.is_symlink() else None,
        )
        if not dashboard_validation_report.get("valid"):
            errors.append("dashboard_validation_failed")
        if index is not None and required_paths["dashboard"].read_text() != dashboard_html(index):
            errors.append("dashboard_content_mismatch")
        stored_dashboard_validation = (
            read_json(required_paths["dashboard_validation"])
            if required_paths["dashboard_validation"].is_file()
            and not required_paths["dashboard_validation"].is_symlink()
            else None
        )
        if stored_dashboard_validation is not None and prohibited_metadata_keys(stored_dashboard_validation):
            errors.append("prohibited_metadata_keys_in_dashboard_validation")
        if stored_dashboard_validation != dashboard_validation_report:
            errors.append("stored_dashboard_validation_mismatch")
    raw_model_cards = manifest.get("model_cards")
    if not isinstance(raw_model_cards, list) or any(not isinstance(card, dict) for card in raw_model_cards):
        errors.append("invalid_model_cards_manifest")
        raw_model_cards = raw_model_cards if isinstance(raw_model_cards, list) else []
    model_cards = [card for card in raw_model_cards if isinstance(card, dict)]
    if not model_cards:
        errors.append("missing_model_cards")
    model_card_keys = [str(card.get("model_key")) for card in model_cards if card.get("model_key")]
    if len(model_card_keys) != len(model_cards) or len(model_card_keys) != len(set(model_card_keys)):
        errors.append("invalid_or_duplicate_model_card_keys")
    retrospective_model_keys = {
        str(row.get("model_key"))
        for matrix in (index or {}).get("retrospective_family_disposition_matrices", [])
        if isinstance(matrix, dict)
        for row in matrix.get("rows", [])
        if isinstance(row, dict) and row.get("model_key")
    }
    if retrospective_model_keys and set(model_card_keys) != retrospective_model_keys:
        errors.append("retrospective_model_card_coverage_mismatch")
    model_card_reports = []
    for card in model_cards:
        if set(card) != REPORT_PACKAGE_MODEL_CARD_KEYS:
            errors.append("model_card_manifest_shape_mismatch")
        card_path_value = card.get("path")
        model_key = str(card.get("model_key"))
        expected_card_path = report_dir / "model_cards" / safe_model_card_filename(model_key)
        if not isinstance(card_path_value, str) or Path(card_path_value).resolve() != expected_card_path.resolve():
            errors.append("invalid_model_card_path")
        if not expected_card_path.is_file() or expected_card_path.is_symlink():
            model_card_reports.append({"model_key": card.get("model_key"), "valid": False, "errors": ["missing_model_card_file"]})
            errors.append("model_card_validation_failed")
            continue
        expected_content: str | None = None
        if index is not None:
            try:
                expected_card = model_card_from_index(index, model_key=model_key)
            except ValueError:
                errors.append("model_card_model_not_indexed")
            else:
                expected_content = model_card_markdown(expected_card)
                if card.get("claim_classification") != expected_card.get("claim_classification"):
                    errors.append("model_card_manifest_claim_mismatch")
                if card.get("readiness_label") != expected_card.get("readiness_label"):
                    errors.append("model_card_manifest_readiness_mismatch")
                if card.get("failed_gate_ids") != expected_card.get("failed_gate_ids"):
                    errors.append("model_card_manifest_failed_gates_mismatch")
        card_report = validate_model_card_content(
            expected_card_path.read_text(),
            expected_content=expected_content,
        )
        card_report["model_key"] = card.get("model_key")
        card_report["path"] = str(expected_card_path)
        if not card_report["valid"]:
            errors.append("model_card_validation_failed")
        model_card_reports.append(card_report)
    expected_files = {
        manifest_path.resolve(),
        (report_dir / "lab_index.json").resolve(),
        (report_dir / "dashboard.html").resolve(),
        (report_dir / "dashboard_validation.json").resolve(),
        *{
            (report_dir / "model_cards" / safe_model_card_filename(model_key)).resolve()
            for model_key in model_card_keys
        },
    }
    actual_files = {path.resolve() for path in report_dir.rglob("*") if path.is_file()}
    if actual_files != expected_files:
        errors.append("report_package_file_set_mismatch")
    expected_dirs = {report_dir.resolve(), (report_dir / "model_cards").resolve()}
    actual_dirs = {report_dir.resolve()} | {
        path.resolve() for path in report_dir.rglob("*") if path.is_dir()
    }
    if actual_dirs != expected_dirs or any(path.is_symlink() for path in report_dir.rglob("*")):
        errors.append("report_package_directory_shape_mismatch")
    return {
        "schema_version": REPORT_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "LOCAL_LAB_REPORT_PACKAGE_VALIDATION",
        "claim_classification": "report_package_validation_not_benchmark_claim",
        "report_dir": str(report_dir.resolve()),
        "manifest": str(manifest_path.resolve()),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "dashboard_validation": dashboard_validation_report,
        "model_card_reports": model_card_reports,
        "limitations": [
            "report package validation checks exact file-set, source-index, dashboard, model-card, and metadata safety binding",
            "does not validate SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, steering safety, or production readiness",
        ],
    }


def build_index_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only local Neural Geometry Lab index.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--lab-root", type=Path)
    parser.add_argument("--hf-hub-cache", type=Path)
    parser.add_argument("--wandb-dir", type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--scan-root", action="append", type=Path, default=[])
    parser.add_argument("--family-disposition-matrix", type=Path)
    parser.add_argument("--no-artifact-scan", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    return parser


def run_index(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    index = build_lab_index(
        repo_root=repo_root,
        output_path=output,
        scan_roots=args.scan_root or None,
        lab_root=args.lab_root,
        hf_hub_cache=args.hf_hub_cache,
        wandb_dir=args.wandb_dir,
        run_root=args.run_root,
        family_disposition_matrix_path=args.family_disposition_matrix,
        artifact_scan_enabled=not args.no_artifact_scan,
    )
    print(json.dumps({"index": str(output), "summary": index["summary"], "valid": True}, indent=2, sort_keys=True))
    return output


def main(argv: list[str] | None = None) -> None:
    run_index(build_index_parser().parse_args(argv))


def build_model_card_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render a metadata-only structural model card from a lab index.")
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--format", choices=["json", "markdown"], default=None)
    return parser


def run_model_card(args: argparse.Namespace) -> Path:
    index_path = Path(args.index).resolve()
    index = json.loads(index_path.read_text())
    card = model_card_from_index(index, model_key=str(args.model_key))
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output_format = args.format or ("markdown" if output.suffix.lower() in {".md", ".markdown"} else "json")
    if output_format == "markdown":
        output.write_text(model_card_markdown(card))
    else:
        write_json(output, card)
    print(json.dumps({"model_card": str(output), "model_key": args.model_key, "valid": True}, indent=2, sort_keys=True))
    return output


def model_card_main(argv: list[str] | None = None) -> None:
    run_model_card(build_model_card_parser().parse_args(argv))


def build_dashboard_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render a static metadata-only local lab dashboard from a lab index.")
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def run_dashboard(args: argparse.Namespace) -> Path:
    index_path = Path(args.index).resolve()
    index = json.loads(index_path.read_text())
    output = Path(args.output).resolve()
    repo_root = index.get("repo_root")
    if repo_root:
        assert_path_outside_repo(output, Path(str(repo_root)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(dashboard_html(index))
    print(json.dumps({"dashboard": str(output), "claim_classification": DASHBOARD_CLAIM_CLASSIFICATION, "valid": True}, indent=2, sort_keys=True))
    return output


def dashboard_main(argv: list[str] | None = None) -> None:
    run_dashboard(build_dashboard_parser().parse_args(argv))


def build_validate_dashboard_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a static metadata-only local lab dashboard.")
    parser.add_argument("--dashboard", required=True, type=Path)
    parser.add_argument("--index", type=Path, help="Optional lab index used to confirm failed gate visibility.")
    return parser


def run_validate_dashboard(args: argparse.Namespace) -> dict[str, Any]:
    report = validate_dashboard_file(Path(args.dashboard).resolve(), index_path=Path(args.index).resolve() if args.index else None)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise SystemExit(1)
    return report


def validate_dashboard_main(argv: list[str] | None = None) -> None:
    run_validate_dashboard(build_validate_dashboard_parser().parse_args(argv))


def build_report_package_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only local lab report package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--lab-root", type=Path)
    parser.add_argument("--hf-hub-cache", type=Path)
    parser.add_argument("--wandb-dir", type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--scan-root", action="append", type=Path, default=[])
    parser.add_argument("--family-disposition-matrix", type=Path)
    parser.add_argument("--no-artifact-scan", action="store_true")
    parser.add_argument("--model-key", action="append", default=[])
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def run_report_package(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(args.repo_root).resolve()
    manifest = build_lab_report_package(
        repo_root=repo_root,
        output_dir=Path(args.output_dir).resolve(),
        scan_roots=args.scan_root or None,
        lab_root=args.lab_root,
        hf_hub_cache=args.hf_hub_cache,
        wandb_dir=args.wandb_dir,
        run_root=args.run_root,
        model_keys=args.model_key or None,
        family_disposition_matrix_path=args.family_disposition_matrix,
        artifact_scan_enabled=not args.no_artifact_scan,
    )
    print(
        json.dumps(
            {
                "manifest": manifest["manifest"],
                "dashboard_valid": manifest["dashboard_valid"],
                "model_card_count": len(manifest["model_cards"]),
                "claim_classification": manifest["claim_classification"],
                "valid": bool(manifest["dashboard_valid"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not manifest["dashboard_valid"]:
        raise SystemExit(1)
    return manifest


def report_package_main(argv: list[str] | None = None) -> None:
    run_report_package(build_report_package_parser().parse_args(argv))


def build_validate_report_package_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a metadata-only local lab report package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    return parser


def run_validate_report_package(args: argparse.Namespace) -> dict[str, Any]:
    report = validate_lab_report_package(Path(args.report_dir).resolve())
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise SystemExit(1)
    return report


def validate_report_package_main(argv: list[str] | None = None) -> None:
    run_validate_report_package(build_validate_report_package_parser().parse_args(argv))
