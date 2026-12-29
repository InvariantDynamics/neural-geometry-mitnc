from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result


SPLIT_ASSIGNMENT_SCHEMA_VERSION = "sno.split_assignment_manifest.v0"


def canonical_prompt_text_sha256(text: str) -> str:
    normalized = " ".join(text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def validate_cross_split_prompt_text_uniqueness(
    repo_root: Path,
    assignments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fail closed if any two assigned prompt sets share identical prompt sequences or leak prompt text across split roles."""
    from neural_geometry.prompt_sets import prompt_set_path

    seen_sequences: dict[str, str] = {}
    text_hash_to_roles: dict[str, set[str]] = {}
    errors: list[str] = []
    duplicate_sequences: list[tuple[str, str]] = []

    for item in assignments:
        prompt_set_id = str(item.get("prompt_set_id", "")).strip()
        split_role = str(item.get("split_role", "")).strip()
        if not prompt_set_id or not split_role:
            errors.append("missing_prompt_set_id_or_split_role")
            continue
        ps_path = prompt_set_path(repo_root, prompt_set_id)
        if not ps_path.is_file():
            errors.append(f"prompt_set_not_found:{prompt_set_id}")
            continue
        payload = json.loads(ps_path.read_text(encoding="utf-8"))
        prompts = payload.get("prompts", [])
        index_field = (payload.get("structure") or {}).get("index_field")
        seq_rows = []
        for row in prompts:
            text_hash = canonical_prompt_text_sha256(str(row.get("text", "")))
            text_hash_to_roles.setdefault(text_hash, set()).add(split_role)
            seq_entry: dict[str, Any] = {"text_sha256": text_hash}
            if index_field and index_field in row:
                seq_entry["structure_index"] = row[index_field]
            seq_rows.append(seq_entry)
        seq_digest = hashlib.sha256(
            json.dumps(seq_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if seq_digest in seen_sequences and seen_sequences[seq_digest] != prompt_set_id:
            duplicate_sequences.append((seen_sequences[seq_digest], prompt_set_id))
            errors.append(f"duplicate_prompt_sequence:{seen_sequences[seq_digest]}=={prompt_set_id}")
        else:
            seen_sequences[seq_digest] = prompt_set_id

    cross_split_leaks = {
        th: sorted(roles)
        for th, roles in text_hash_to_roles.items()
        if len(roles) > 1
    }
    if cross_split_leaks:
        errors.append(f"cross_split_prompt_text_leakage:{len(cross_split_leaks)}_shared_texts")

    return {
        "valid": not errors,
        "errors": sorted(set(errors)),
        "duplicate_sequences": duplicate_sequences,
        "cross_split_shared_text_count": len(cross_split_leaks),
        "unique_prompt_text_count": len(text_hash_to_roles),
    }
GATE_REPORT_SCHEMA_VERSION = "sno.gate_report.v0"
BENCHMARK_RUN_MANIFEST_SCHEMA_VERSION = "sno.benchmark_run_manifest.v0"
ACTIVATION_MANIFEST_SCHEMA_VERSION = "sno.activation_manifest.v0"
BEHAVIOR_MANIFEST_SCHEMA_VERSION = "sno.behavior_manifest.v0"
METRIC_BUNDLE_MANIFEST_SCHEMA_VERSION = "sno.metric_bundle_manifest.v0"
BENCHMARK_REPORT_PACKAGE_SCHEMA_VERSION = "sno.benchmark_report_package.v0"
VALIDATION_SCHEMA_VERSION = "sno.benchmark_contract_validation.v0"
COLLECTION_VALIDATION_SCHEMA_VERSION = "sno.benchmark_contract_collection_validation.v0"

BENCHMARK_CONTRACT_EVIDENCE_CLASS = "BENCHMARK_CONTRACT"
GATE_REPORT_CONTRACT_EVIDENCE_CLASS = "BENCHMARK_GATE_REPORT_CONTRACT"
GATE_REPORT_COMPUTED_EVIDENCE_CLASS = "BENCHMARK_GATE_REPORT_COMPUTED"
BENCHMARK_RUN_MANIFEST_CONTRACT_EVIDENCE_CLASS = "BENCHMARK_RUN_MANIFEST_CONTRACT"
ACTIVATION_MANIFEST_CONTRACT_EVIDENCE_CLASS = "BENCHMARK_ACTIVATION_MANIFEST_CONTRACT"
BEHAVIOR_MANIFEST_CONTRACT_EVIDENCE_CLASS = "BENCHMARK_BEHAVIOR_MANIFEST_CONTRACT"
METRIC_BUNDLE_MANIFEST_CONTRACT_EVIDENCE_CLASS = "BENCHMARK_METRIC_BUNDLE_MANIFEST_CONTRACT"
BENCHMARK_REPORT_PACKAGE_CONTRACT_EVIDENCE_CLASS = "BENCHMARK_REPORT_PACKAGE_CONTRACT"
CONTRACT_ONLY_CLAIM_CLASSIFICATION = "contract_only_not_benchmark_evidence"
GATE_REPORT_ONLY_CLAIM_CLASSIFICATION = "gate_report_contract_only"
GATE_REPORT_COMPUTED_CLAIM_CLASSIFICATION = "computed_gate_report_not_benchmark_claim"
RUN_MANIFEST_ONLY_CLAIM_CLASSIFICATION = "run_manifest_contract_only_not_benchmark_evidence"
ARTIFACT_MANIFEST_ONLY_CLAIM_CLASSIFICATION = "artifact_manifest_contract_only_not_benchmark_evidence"
METRIC_BUNDLE_MANIFEST_ONLY_CLAIM_CLASSIFICATION = "metric_bundle_manifest_contract_only_not_benchmark_evidence"
BENCHMARK_REPORT_PACKAGE_ONLY_CLAIM_CLASSIFICATION = "benchmark_report_contract_only_not_benchmark_evidence"

REQUIRED_SPLIT_ROLES = {
    "METRIC_TRAINING",
    "CALIBRATION",
    "PRIMARY_EVALUATION",
    "REPLICATION",
}

REQUIRED_GATE_IDS = {
    "G1_CONTRACT_INTEGRITY",
    "G2_SPLIT_ISOLATION",
    "G3_CONTROL_EXPECTATIONS",
    "G4_STATISTICAL_VALIDITY",
    "G5_TOPOLOGY_VALIDITY",
    "G6_REPORT_COMPLETENESS",
    "G7_CLAIM_BOUNDARY",
}

ALLOWED_GATE_STATUSES = {"PASS", "FAIL", "NEEDS_HUMAN_REVIEW", "NOT_RUN"}
ALLOWED_ARTIFACT_STORAGE_CLASSES = {"external_lab_reference"}
ALLOWED_NORMALIZATIONS = {"none", "mean_centered", "unit_norm"}
ALLOWED_STATISTICAL_CORRECTIONS = {"bonferroni", "none"}
ALLOWED_EFFECT_SIZES = {"dcor", "paired_ome_delta"}
REQUIRED_METRIC_FAMILIES = {
    "projection_shadow",
    "structural_observability",
    "local_geometry_distortion",
    "observer_metric_error",
}
DEFAULT_BENCHMARK_BASELINES = [
    "flat_feature_model",
    "randomized_label_control",
    "degree_preserving_or_structure_shuffled_control",
]
DEFAULT_POSITIVE_CONTROLS = ["weekdays_cyclic_order", "months_cyclic_order"]
DEFAULT_NEGATIVE_CONTROLS = ["letters_interval_order", "shuffled_label_control"]
DEFAULT_FAILURE_TAXONOMY = [
    {
        "failure_id": "contract_incomplete",
        "severity": "blocking",
        "trigger": "a required manifest, gate, control, statistic, limitation, or artifact reference is absent",
        "response": "block benchmark claims and regenerate the report package from complete manifests",
    },
    {
        "failure_id": "control_mismatch",
        "severity": "blocking",
        "trigger": "positive or negative controls do not match the declared control expectations",
        "response": "block H1/H2 claims and preserve the failed control report for review",
    },
    {
        "failure_id": "statistical_unit_violation",
        "severity": "blocking",
        "trigger": "resampling or inference uses prompt-level units instead of concept-exemplar-template-seed-checkpoint clusters",
        "response": "reject the report package and rerun with cluster-aware inference",
    },
]
ALLOWED_GATE_REPORT_CLASSES = {
    GATE_REPORT_CONTRACT_EVIDENCE_CLASS: GATE_REPORT_ONLY_CLAIM_CLASSIFICATION,
    GATE_REPORT_COMPUTED_EVIDENCE_CLASS: GATE_REPORT_COMPUTED_CLAIM_CLASSIFICATION,
}
CLUSTER_UNIT = "concept_exemplar_template_seed_checkpoint"
REQUIRED_RUN_ARTIFACT_KINDS = {
    "model_registry",
    "split_assignment_manifest",
    "gate_report",
    "smoke_suite_spec",
    "activation_manifest",
    "behavior_manifest",
    "metric_bundle_manifest",
}

SPLIT_MANIFEST_FIELDS = {
    "schema_version",
    "split_manifest_id",
    "benchmark_id",
    "evidence_class",
    "claim_classification",
    "split_policy",
    "assignments",
    "limitations",
}
SPLIT_ASSIGNMENT_FIELDS = {
    "assignment_id",
    "split_role",
    "concept_family",
    "prompt_set_id",
    "cluster_manifest_id",
    "unit_ids",
    "template_ids",
    "seeds",
    "allowed_use",
}
GATE_REPORT_FIELDS = {
    "schema_version",
    "gate_report_id",
    "benchmark_id",
    "evidence_class",
    "claim_classification",
    "overall_status",
    "human_review_required",
    "computed_at",
    "gate_results",
    "limitations",
}
GATE_RESULT_FIELDS = {
    "gate_id",
    "gate_name",
    "threshold",
    "observed_value",
    "status",
    "justification",
    "blocks_claims",
}
RUN_MANIFEST_FIELDS = {
    "schema_version",
    "run_manifest_id",
    "benchmark_id",
    "evidence_class",
    "claim_classification",
    "model_ref",
    "frame_policy",
    "split_manifest_id",
    "gate_report_id",
    "artifact_refs",
    "limitations",
}
MODEL_REF_FIELDS = {
    "registry_id",
    "model_key",
    "model_id",
    "model_revision",
}
FRAME_POLICY_FIELDS = {
    "layer_indices",
    "token_position",
    "distance_metrics",
    "aggregation",
}
ARTIFACT_REF_FIELDS = {
    "artifact_kind",
    "artifact_id",
    "path",
    "sha256",
    "evidence_class",
}
ARTIFACT_MANIFEST_FIELDS = {
    "schema_version",
    "manifest_id",
    "benchmark_id",
    "run_manifest_id",
    "evidence_class",
    "claim_classification",
    "model_ref",
    "frame_policy",
    "split_manifest_id",
    "cluster_manifest_hash",
    "split_role",
    "hook_point",
    "normalization",
    "artifact_uri",
    "sha256",
    "storage_class",
    "statistical_metadata",
    "limitations",
}
METRIC_BUNDLE_MANIFEST_FIELDS = {
    "schema_version",
    "manifest_id",
    "benchmark_id",
    "run_manifest_id",
    "evidence_class",
    "claim_classification",
    "model_ref",
    "frame_policy",
    "split_manifest_id",
    "cluster_manifest_hash",
    "split_role",
    "activation_manifest_id",
    "behavior_manifest_id",
    "metric_families",
    "baselines",
    "statistical_metadata",
    "artifact_uri",
    "sha256",
    "storage_class",
    "limitations",
}
BENCHMARK_REPORT_PACKAGE_FIELDS = {
    "schema_version",
    "report_package_id",
    "benchmark_id",
    "run_manifest_id",
    "gate_report_id",
    "metric_bundle_manifest_id",
    "evidence_class",
    "claim_classification",
    "baselines",
    "controls",
    "statistics",
    "gate_results",
    "metric_bundle_refs",
    "failure_taxonomy",
    "limitations",
}
BENCHMARK_REPORT_CONTROLS_FIELDS = {"positive_controls", "negative_controls"}
BENCHMARK_REPORT_FAILURE_FIELDS = {"failure_id", "severity", "trigger", "response"}
STATISTICAL_METADATA_FIELDS = {
    "permutation_count",
    "bootstrap_count",
    "correction",
    "alpha",
    "effect_size",
    "cluster_unit",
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
    "hidden_state",
    "hidden_states",
    "logit",
    "logits",
    "raw_logit",
    "raw_logits",
    "model_output",
    "model_outputs",
    "token_values",
}


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def reject_unknown_fields(payload: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"{context} contains unsupported fields: {unknown}")


def reject_sensitive_fields(value: Any, *, path: str = "contract") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            if key_text.lower() in SENSITIVE_FIELD_NAMES:
                raise ValueError(f"sensitive field is not allowed in benchmark contracts: {path}.{key_text}")
            reject_sensitive_fields(child, path=f"{path}.{key_text}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_sensitive_fields(child, path=f"{path}[{index}]")


def require_string(payload: dict[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def require_bool(payload: dict[str, Any], field: str) -> bool:
    value = payload.get(field)
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be boolean")
    return value


def require_string_list(payload: dict[str, Any], field: str) -> list[str]:
    value = payload.get(field)
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{field} must be a non-empty list of strings")
    return value


def require_int_list(payload: dict[str, Any], field: str) -> list[int]:
    value = payload.get(field)
    if not isinstance(value, list) or not value or any(not isinstance(item, int) or isinstance(item, bool) for item in value):
        raise ValueError(f"{field} must be a non-empty list of integers")
    return value


def require_layer_indices(payload: dict[str, Any], field: str) -> list[int]:
    values = require_int_list(payload, field)
    if any(value < 0 for value in values):
        raise ValueError(f"{field} must contain non-negative integers")
    if len(set(values)) != len(values):
        raise ValueError(f"{field} must contain unique integers")
    if values != sorted(values):
        raise ValueError(f"{field} must be sorted")
    return values


def require_gate_scalar(payload: dict[str, Any], field: str) -> str | int | float:
    value = payload.get(field)
    if isinstance(value, str) and value:
        return value
    if isinstance(value, int | float) and not isinstance(value, bool):
        return value
    raise ValueError(f"{field} must be a non-empty string or numeric value")


def require_positive_int(payload: dict[str, Any], field: str) -> int:
    value = payload.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def require_alpha(payload: dict[str, Any], field: str) -> float:
    value = payload.get(field)
    if not isinstance(value, int | float) or isinstance(value, bool) or value <= 0 or value > 1:
        raise ValueError(f"{field} must be numeric in the interval (0, 1]")
    return float(value)


def require_sha256(payload: dict[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    if len(value) != 64:
        raise ValueError(f"{field} must be a 64-character hex string")
    if not all(c in "0123456789abcdefABCDEF" for c in value):
        raise ValueError(f"{field} must be a valid hex string")
    return value.lower()


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def relative_artifact_path(path: Path, output_dir: Path) -> str:
    return Path(os.path.relpath(path.resolve(), output_dir.resolve())).as_posix()


def validate_limitations(limitations: Any) -> None:
    if not isinstance(limitations, list) or not limitations:
        raise ValueError("limitations must be a non-empty list")
    if any(not isinstance(item, str) or not item for item in limitations):
        raise ValueError("limitations must contain only non-empty strings")


def validate_statistical_metadata(metadata: Any) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        raise ValueError("statistical_metadata must be an object")
    reject_unknown_fields(metadata, STATISTICAL_METADATA_FIELDS, "statistical_metadata")
    missing = sorted(STATISTICAL_METADATA_FIELDS - set(metadata))
    if missing:
        raise ValueError(f"statistical_metadata is missing required fields: {missing}")
    permutation_count = require_positive_int(metadata, "permutation_count")
    bootstrap_count = require_positive_int(metadata, "bootstrap_count")
    correction = require_string(metadata, "correction")
    if correction not in ALLOWED_STATISTICAL_CORRECTIONS:
        raise ValueError(f"unsupported statistical correction: {correction!r}")
    alpha = require_alpha(metadata, "alpha")
    effect_size = require_string(metadata, "effect_size")
    if effect_size not in ALLOWED_EFFECT_SIZES:
        raise ValueError(f"unsupported effect_size: {effect_size!r}")
    cluster_unit = require_string(metadata, "cluster_unit")
    if cluster_unit != CLUSTER_UNIT:
        raise ValueError(f"cluster_unit must be {CLUSTER_UNIT!r}; prompt-level resampling is prohibited")
    return {
        "permutation_count": permutation_count,
        "bootstrap_count": bootstrap_count,
        "correction": correction,
        "alpha": alpha,
        "effect_size": effect_size,
        "cluster_unit": cluster_unit,
    }


def validate_split_assignment_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    reject_sensitive_fields(manifest)
    reject_unknown_fields(manifest, SPLIT_MANIFEST_FIELDS, "split assignment manifest")
    required = {
        "schema_version",
        "split_manifest_id",
        "benchmark_id",
        "evidence_class",
        "claim_classification",
        "split_policy",
        "assignments",
        "limitations",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise ValueError(f"split assignment manifest is missing required fields: {missing}")
    if manifest["schema_version"] != SPLIT_ASSIGNMENT_SCHEMA_VERSION:
        raise ValueError(f"unsupported split assignment schema: {manifest['schema_version']!r}")
    require_string(manifest, "split_manifest_id")
    benchmark_id = require_string(manifest, "benchmark_id")
    require_string(manifest, "split_policy")
    if manifest["evidence_class"] != BENCHMARK_CONTRACT_EVIDENCE_CLASS:
        raise ValueError(f"split assignment evidence_class must be {BENCHMARK_CONTRACT_EVIDENCE_CLASS}")
    if manifest["claim_classification"] != CONTRACT_ONLY_CLAIM_CLASSIFICATION:
        raise ValueError(f"split assignment claim_classification must be {CONTRACT_ONLY_CLAIM_CLASSIFICATION}")
    validate_limitations(manifest["limitations"])
    assignments = manifest["assignments"]
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("assignments must be a non-empty list")

    roles_seen: set[str] = set()
    assignment_ids: set[str] = set()
    unit_owner: dict[str, str] = {}
    cluster_owner: dict[str, str] = {}
    template_owner: dict[str, str] = {}
    seed_owner: dict[int, str] = {}
    for assignment in assignments:
        if not isinstance(assignment, dict):
            raise ValueError("assignments must contain objects")
        reject_unknown_fields(assignment, SPLIT_ASSIGNMENT_FIELDS, "split assignment")
        missing_assignment = sorted(SPLIT_ASSIGNMENT_FIELDS - set(assignment))
        if missing_assignment:
            raise ValueError(f"split assignment is missing required fields: {missing_assignment}")
        assignment_id = require_string(assignment, "assignment_id")
        if assignment_id in assignment_ids:
            raise ValueError(f"duplicate assignment_id: {assignment_id}")
        assignment_ids.add(assignment_id)
        role = require_string(assignment, "split_role")
        if role not in REQUIRED_SPLIT_ROLES:
            raise ValueError(f"unsupported split_role: {role!r}")
        roles_seen.add(role)
        require_string(assignment, "concept_family")
        require_string(assignment, "prompt_set_id")
        cluster_manifest_id = require_string(assignment, "cluster_manifest_id")
        require_string(assignment, "allowed_use")
        template_ids = require_string_list(assignment, "template_ids")
        unit_ids = require_string_list(assignment, "unit_ids")
        seeds = require_int_list(assignment, "seeds")
        if len(set(template_ids)) != len(template_ids):
            raise ValueError(f"assignment {assignment_id} has duplicate template_ids")
        if len(set(unit_ids)) != len(unit_ids):
            raise ValueError(f"assignment {assignment_id} has duplicate unit_ids")
        previous_cluster_role = cluster_owner.setdefault(cluster_manifest_id, role)
        if previous_cluster_role != role:
            raise ValueError(f"cluster_manifest_id leaks across split roles: {cluster_manifest_id}")
        for template_id in template_ids:
            previous_template_role = template_owner.setdefault(template_id, role)
            if previous_template_role != role:
                raise ValueError(f"template_id leaks across split roles: {template_id}")
        for seed in seeds:
            previous_seed_role = seed_owner.setdefault(seed, role)
            if previous_seed_role != role:
                raise ValueError(f"seed leaks across split roles: {seed}")
        for unit_id in unit_ids:
            previous_role = unit_owner.setdefault(unit_id, role)
            if previous_role != role:
                raise ValueError(f"unit_id assigned to multiple split roles: {unit_id}")

    missing_roles = sorted(REQUIRED_SPLIT_ROLES - roles_seen)
    if missing_roles:
        raise ValueError(f"split assignment manifest is missing split roles: {missing_roles}")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "contract_kind": "split_assignment_manifest",
        "benchmark_id": benchmark_id,
        "split_roles": sorted(roles_seen),
        "assignment_count": len(assignments),
        "valid": True,
    }


def validate_gate_report(report: dict[str, Any]) -> dict[str, Any]:
    reject_sensitive_fields(report)
    reject_unknown_fields(report, GATE_REPORT_FIELDS, "gate report")
    required = {
        "schema_version",
        "gate_report_id",
        "benchmark_id",
        "evidence_class",
        "claim_classification",
        "overall_status",
        "human_review_required",
        "gate_results",
        "limitations",
    }
    missing = sorted(required - set(report))
    if missing:
        raise ValueError(f"gate report is missing required fields: {missing}")
    if report["schema_version"] != GATE_REPORT_SCHEMA_VERSION:
        raise ValueError(f"unsupported gate report schema: {report['schema_version']!r}")
    require_string(report, "gate_report_id")
    benchmark_id = require_string(report, "benchmark_id")
    evidence_class = require_string(report, "evidence_class")
    claim_classification = require_string(report, "claim_classification")
    expected_claim_classification = ALLOWED_GATE_REPORT_CLASSES.get(evidence_class)
    if expected_claim_classification is None:
        allowed = ", ".join(sorted(ALLOWED_GATE_REPORT_CLASSES))
        raise ValueError(f"unsupported gate report evidence_class: {evidence_class!r}; expected one of: {allowed}")
    if claim_classification != expected_claim_classification:
        raise ValueError(
            f"gate report claim_classification must be {expected_claim_classification} for evidence_class {evidence_class}"
        )
    overall_status = require_string(report, "overall_status")
    if overall_status not in ALLOWED_GATE_STATUSES:
        raise ValueError(f"unsupported overall_status: {overall_status!r}")
    require_bool(report, "human_review_required")
    validate_limitations(report["limitations"])
    gate_results = report["gate_results"]
    if not isinstance(gate_results, list) or not gate_results:
        raise ValueError("gate_results must be a non-empty list")

    gate_ids: set[str] = set()
    for gate_result in gate_results:
        if not isinstance(gate_result, dict):
            raise ValueError("gate_results must contain objects")
        reject_unknown_fields(gate_result, GATE_RESULT_FIELDS, "gate result")
        missing_result = sorted(GATE_RESULT_FIELDS - set(gate_result))
        if missing_result:
            raise ValueError(f"gate result is missing required fields: {missing_result}")
        gate_id = require_string(gate_result, "gate_id")
        if gate_id in gate_ids:
            raise ValueError(f"duplicate gate_id: {gate_id}")
        gate_ids.add(gate_id)
        require_string(gate_result, "gate_name")
        require_gate_scalar(gate_result, "threshold")
        require_gate_scalar(gate_result, "observed_value")
        status = require_string(gate_result, "status")
        if status not in ALLOWED_GATE_STATUSES:
            raise ValueError(f"unsupported gate status: {status!r}")
        require_string(gate_result, "justification")
        if require_bool(gate_result, "blocks_claims") is not True:
            raise ValueError(f"required gate must block claims when unresolved or failing: {gate_id}")
    missing_gates = sorted(REQUIRED_GATE_IDS - gate_ids)
    if missing_gates:
        raise ValueError(f"gate report is missing required gates: {missing_gates}")
    unknown_gates = sorted(gate_ids - REQUIRED_GATE_IDS)
    if unknown_gates:
        raise ValueError(f"gate report contains unsupported gates: {unknown_gates}")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "contract_kind": "gate_report",
        "benchmark_id": benchmark_id,
        "gate_count": len(gate_results),
        "gate_ids": sorted(gate_ids),
        "overall_status": overall_status,
        "valid": True,
    }


def validate_benchmark_run_manifest(manifest: dict[str, Any], *, base_dir: Path | None = None) -> dict[str, Any]:
    reject_sensitive_fields(manifest)
    reject_unknown_fields(manifest, RUN_MANIFEST_FIELDS, "benchmark run manifest")
    required = {
        "schema_version",
        "run_manifest_id",
        "benchmark_id",
        "evidence_class",
        "claim_classification",
        "model_ref",
        "frame_policy",
        "split_manifest_id",
        "gate_report_id",
        "artifact_refs",
        "limitations",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise ValueError(f"benchmark run manifest is missing required fields: {missing}")
    if manifest["schema_version"] != BENCHMARK_RUN_MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"unsupported benchmark run manifest schema: {manifest['schema_version']!r}")
    require_string(manifest, "run_manifest_id")
    benchmark_id = require_string(manifest, "benchmark_id")
    if manifest["evidence_class"] != BENCHMARK_RUN_MANIFEST_CONTRACT_EVIDENCE_CLASS:
        raise ValueError(f"benchmark run manifest evidence_class must be {BENCHMARK_RUN_MANIFEST_CONTRACT_EVIDENCE_CLASS}")
    if manifest["claim_classification"] != RUN_MANIFEST_ONLY_CLAIM_CLASSIFICATION:
        raise ValueError(f"benchmark run manifest claim_classification must be {RUN_MANIFEST_ONLY_CLAIM_CLASSIFICATION}")
    split_manifest_id = require_string(manifest, "split_manifest_id")
    gate_report_id = require_string(manifest, "gate_report_id")
    validate_limitations(manifest["limitations"])

    model_ref = manifest["model_ref"]
    if not isinstance(model_ref, dict):
        raise ValueError("model_ref must be an object")
    reject_unknown_fields(model_ref, MODEL_REF_FIELDS, "model_ref")
    missing_model = sorted(MODEL_REF_FIELDS - set(model_ref))
    if missing_model:
        raise ValueError(f"model_ref is missing required fields: {missing_model}")
    model_key = require_string(model_ref, "model_key")
    require_string(model_ref, "registry_id")
    require_string(model_ref, "model_id")
    require_string(model_ref, "model_revision")

    frame_policy = manifest["frame_policy"]
    if not isinstance(frame_policy, dict):
        raise ValueError("frame_policy must be an object")
    reject_unknown_fields(frame_policy, FRAME_POLICY_FIELDS, "frame_policy")
    missing_frame = sorted(FRAME_POLICY_FIELDS - set(frame_policy))
    if missing_frame:
        raise ValueError(f"frame_policy is missing required fields: {missing_frame}")
    layer_indices = require_layer_indices(frame_policy, "layer_indices")
    require_string(frame_policy, "token_position")
    require_string(frame_policy, "aggregation")
    distance_metrics = require_string_list(frame_policy, "distance_metrics")
    if len(set(distance_metrics)) != len(distance_metrics):
        raise ValueError("distance_metrics must contain unique strings")

    artifact_refs = manifest["artifact_refs"]
    if not isinstance(artifact_refs, list) or not artifact_refs:
        raise ValueError("artifact_refs must be a non-empty list")
    artifact_kinds: set[str] = set()
    artifact_ids: set[str] = set()
    artifact_by_kind: dict[str, dict[str, Any]] = {}
    for artifact_ref in artifact_refs:
        if not isinstance(artifact_ref, dict):
            raise ValueError("artifact_refs must contain objects")
        reject_unknown_fields(artifact_ref, ARTIFACT_REF_FIELDS, "artifact_ref")
        missing_artifact = sorted(ARTIFACT_REF_FIELDS - set(artifact_ref))
        if missing_artifact:
            raise ValueError(f"artifact_ref is missing required fields: {missing_artifact}")
        artifact_kind = require_string(artifact_ref, "artifact_kind")
        artifact_id = require_string(artifact_ref, "artifact_id")
        artifact_path = require_string(artifact_ref, "path")
        require_string(artifact_ref, "evidence_class")
        require_sha256(artifact_ref, "sha256")
        if artifact_kind in artifact_kinds:
            raise ValueError(f"duplicate artifact_kind: {artifact_kind}")
        if artifact_id in artifact_ids:
            raise ValueError(f"duplicate artifact_id: {artifact_id}")
        artifact_kinds.add(artifact_kind)
        artifact_ids.add(artifact_id)
        artifact_by_kind[artifact_kind] = artifact_ref
        resolved = Path(artifact_path)
        if base_dir is not None and not resolved.is_absolute():
            resolved = base_dir / resolved
        if base_dir is not None:
            if not resolved.exists():
                raise ValueError(f"artifact_ref path does not exist: {resolved}")
            actual_hash = compute_file_sha256(resolved)
            expected_hash = artifact_ref["sha256"].lower()
            if actual_hash != expected_hash:
                raise ValueError(
                    f"artifact_ref sha256 mismatch for {artifact_kind}: expected {expected_hash}, got {actual_hash}"
                )

    missing_artifacts = sorted(REQUIRED_RUN_ARTIFACT_KINDS - artifact_kinds)
    if missing_artifacts:
        raise ValueError(f"benchmark run manifest is missing artifact kinds: {missing_artifacts}")

    split_artifact = artifact_by_kind.get("split_assignment_manifest")
    if split_artifact is not None and split_artifact["artifact_id"] != split_manifest_id:
        raise ValueError(
            f"split_assignment_manifest artifact_id ({split_artifact['artifact_id']}) "
            f"does not match split_manifest_id ({split_manifest_id})"
        )
    gate_artifact = artifact_by_kind.get("gate_report")
    if gate_artifact is not None and gate_artifact["artifact_id"] != gate_report_id:
        raise ValueError(
            f"gate_report artifact_id ({gate_artifact['artifact_id']}) "
            f"does not match gate_report_id ({gate_report_id})"
        )

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "contract_kind": "benchmark_run_manifest",
        "benchmark_id": benchmark_id,
        "model_key": model_key,
        "layer_indices": layer_indices,
        "split_manifest_id": split_manifest_id,
        "gate_report_id": gate_report_id,
        "artifact_kinds": sorted(artifact_kinds),
        "valid": True,
    }


def validate_artifact_manifest(
    manifest: dict[str, Any], *, schema_version: str, evidence_class: str, contract_kind: str
) -> dict[str, Any]:
    reject_sensitive_fields(manifest)
    reject_unknown_fields(manifest, ARTIFACT_MANIFEST_FIELDS, contract_kind)
    missing = sorted(ARTIFACT_MANIFEST_FIELDS - set(manifest))
    if missing:
        raise ValueError(f"{contract_kind} is missing required fields: {missing}")
    if manifest["schema_version"] != schema_version:
        raise ValueError(f"unsupported {contract_kind} schema: {manifest['schema_version']!r}")
    manifest_id = require_string(manifest, "manifest_id")
    benchmark_id = require_string(manifest, "benchmark_id")
    run_manifest_id = require_string(manifest, "run_manifest_id")
    split_manifest_id = require_string(manifest, "split_manifest_id")
    require_sha256(manifest, "cluster_manifest_hash")
    split_role = require_string(manifest, "split_role")
    if split_role not in REQUIRED_SPLIT_ROLES:
        raise ValueError(f"unsupported split_role: {split_role!r}")
    require_string(manifest, "hook_point")
    normalization = require_string(manifest, "normalization")
    if normalization not in ALLOWED_NORMALIZATIONS:
        raise ValueError(f"unsupported normalization: {normalization!r}")
    artifact_uri = require_string(manifest, "artifact_uri")
    if not artifact_uri.startswith("lab://"):
        raise ValueError("artifact_uri must use the lab:// URI scheme")
    storage_class = require_string(manifest, "storage_class")
    if storage_class not in ALLOWED_ARTIFACT_STORAGE_CLASSES:
        raise ValueError(f"unsupported storage_class: {storage_class!r}")
    require_sha256(manifest, "sha256")
    if manifest["evidence_class"] != evidence_class:
        raise ValueError(f"{contract_kind} evidence_class must be {evidence_class}")
    if manifest["claim_classification"] != ARTIFACT_MANIFEST_ONLY_CLAIM_CLASSIFICATION:
        raise ValueError(f"{contract_kind} claim_classification must be {ARTIFACT_MANIFEST_ONLY_CLAIM_CLASSIFICATION}")
    statistical_metadata = validate_statistical_metadata(manifest["statistical_metadata"])
    validate_limitations(manifest["limitations"])

    model_ref = manifest["model_ref"]
    if not isinstance(model_ref, dict):
        raise ValueError("model_ref must be an object")
    reject_unknown_fields(model_ref, MODEL_REF_FIELDS, "model_ref")
    missing_model = sorted(MODEL_REF_FIELDS - set(model_ref))
    if missing_model:
        raise ValueError(f"model_ref is missing required fields: {missing_model}")
    model_key = require_string(model_ref, "model_key")
    require_string(model_ref, "registry_id")
    require_string(model_ref, "model_id")
    require_string(model_ref, "model_revision")

    frame_policy = manifest["frame_policy"]
    if not isinstance(frame_policy, dict):
        raise ValueError("frame_policy must be an object")
    reject_unknown_fields(frame_policy, FRAME_POLICY_FIELDS, "frame_policy")
    missing_frame = sorted(FRAME_POLICY_FIELDS - set(frame_policy))
    if missing_frame:
        raise ValueError(f"frame_policy is missing required fields: {missing_frame}")
    layer_indices = require_layer_indices(frame_policy, "layer_indices")
    require_string(frame_policy, "token_position")
    require_string(frame_policy, "aggregation")
    distance_metrics = require_string_list(frame_policy, "distance_metrics")
    if len(set(distance_metrics)) != len(distance_metrics):
        raise ValueError("distance_metrics must contain unique strings")

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "contract_kind": contract_kind,
        "manifest_id": manifest_id,
        "benchmark_id": benchmark_id,
        "run_manifest_id": run_manifest_id,
        "split_manifest_id": split_manifest_id,
        "split_role": split_role,
        "model_key": model_key,
        "layer_indices": layer_indices,
        "storage_class": storage_class,
        "cluster_unit": statistical_metadata["cluster_unit"],
        "valid": True,
    }


def validate_activation_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    return validate_artifact_manifest(
        manifest,
        schema_version=ACTIVATION_MANIFEST_SCHEMA_VERSION,
        evidence_class=ACTIVATION_MANIFEST_CONTRACT_EVIDENCE_CLASS,
        contract_kind="activation_manifest",
    )


def validate_behavior_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    return validate_artifact_manifest(
        manifest,
        schema_version=BEHAVIOR_MANIFEST_SCHEMA_VERSION,
        evidence_class=BEHAVIOR_MANIFEST_CONTRACT_EVIDENCE_CLASS,
        contract_kind="behavior_manifest",
    )


def validate_metric_bundle_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    reject_sensitive_fields(manifest)
    reject_unknown_fields(manifest, METRIC_BUNDLE_MANIFEST_FIELDS, "metric_bundle_manifest")
    missing = sorted(METRIC_BUNDLE_MANIFEST_FIELDS - set(manifest))
    if missing:
        raise ValueError(f"metric_bundle_manifest is missing required fields: {missing}")
    if manifest["schema_version"] != METRIC_BUNDLE_MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"unsupported metric_bundle_manifest schema: {manifest['schema_version']!r}")
    manifest_id = require_string(manifest, "manifest_id")
    benchmark_id = require_string(manifest, "benchmark_id")
    run_manifest_id = require_string(manifest, "run_manifest_id")
    split_manifest_id = require_string(manifest, "split_manifest_id")
    require_sha256(manifest, "cluster_manifest_hash")
    split_role = require_string(manifest, "split_role")
    if split_role not in REQUIRED_SPLIT_ROLES:
        raise ValueError(f"unsupported split_role: {split_role!r}")
    activation_manifest_id = require_string(manifest, "activation_manifest_id")
    behavior_manifest_id = require_string(manifest, "behavior_manifest_id")
    metric_families = set(require_string_list(manifest, "metric_families"))
    missing_metric_families = sorted(REQUIRED_METRIC_FAMILIES - metric_families)
    if missing_metric_families:
        raise ValueError(f"metric_bundle_manifest is missing metric families: {missing_metric_families}")
    unknown_metric_families = sorted(metric_families - REQUIRED_METRIC_FAMILIES)
    if unknown_metric_families:
        raise ValueError(f"metric_bundle_manifest contains unsupported metric families: {unknown_metric_families}")
    baselines = require_string_list(manifest, "baselines")
    if len(set(baselines)) != len(baselines):
        raise ValueError("baselines must contain unique strings")
    artifact_uri = require_string(manifest, "artifact_uri")
    if not artifact_uri.startswith("lab://"):
        raise ValueError("artifact_uri must use the lab:// URI scheme")
    storage_class = require_string(manifest, "storage_class")
    if storage_class not in ALLOWED_ARTIFACT_STORAGE_CLASSES:
        raise ValueError(f"unsupported storage_class: {storage_class!r}")
    require_sha256(manifest, "sha256")
    if manifest["evidence_class"] != METRIC_BUNDLE_MANIFEST_CONTRACT_EVIDENCE_CLASS:
        raise ValueError(f"metric_bundle_manifest evidence_class must be {METRIC_BUNDLE_MANIFEST_CONTRACT_EVIDENCE_CLASS}")
    if manifest["claim_classification"] != METRIC_BUNDLE_MANIFEST_ONLY_CLAIM_CLASSIFICATION:
        raise ValueError(
            f"metric_bundle_manifest claim_classification must be {METRIC_BUNDLE_MANIFEST_ONLY_CLAIM_CLASSIFICATION}"
        )
    statistical_metadata = validate_statistical_metadata(manifest["statistical_metadata"])
    validate_limitations(manifest["limitations"])

    model_ref = manifest["model_ref"]
    if not isinstance(model_ref, dict):
        raise ValueError("model_ref must be an object")
    reject_unknown_fields(model_ref, MODEL_REF_FIELDS, "model_ref")
    missing_model = sorted(MODEL_REF_FIELDS - set(model_ref))
    if missing_model:
        raise ValueError(f"model_ref is missing required fields: {missing_model}")
    model_key = require_string(model_ref, "model_key")
    require_string(model_ref, "registry_id")
    require_string(model_ref, "model_id")
    require_string(model_ref, "model_revision")

    frame_policy = manifest["frame_policy"]
    if not isinstance(frame_policy, dict):
        raise ValueError("frame_policy must be an object")
    reject_unknown_fields(frame_policy, FRAME_POLICY_FIELDS, "frame_policy")
    missing_frame = sorted(FRAME_POLICY_FIELDS - set(frame_policy))
    if missing_frame:
        raise ValueError(f"frame_policy is missing required fields: {missing_frame}")
    layer_indices = require_layer_indices(frame_policy, "layer_indices")
    require_string(frame_policy, "token_position")
    require_string(frame_policy, "aggregation")
    distance_metrics = require_string_list(frame_policy, "distance_metrics")
    if len(set(distance_metrics)) != len(distance_metrics):
        raise ValueError("distance_metrics must contain unique strings")

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "contract_kind": "metric_bundle_manifest",
        "manifest_id": manifest_id,
        "benchmark_id": benchmark_id,
        "run_manifest_id": run_manifest_id,
        "split_manifest_id": split_manifest_id,
        "split_role": split_role,
        "model_key": model_key,
        "layer_indices": layer_indices,
        "activation_manifest_id": activation_manifest_id,
        "behavior_manifest_id": behavior_manifest_id,
        "metric_families": sorted(metric_families),
        "storage_class": storage_class,
        "cluster_unit": statistical_metadata["cluster_unit"],
        "valid": True,
    }


def validate_benchmark_report_package(report: dict[str, Any]) -> dict[str, Any]:
    reject_sensitive_fields(report)
    reject_unknown_fields(report, BENCHMARK_REPORT_PACKAGE_FIELDS, "benchmark_report_package")
    missing = sorted(BENCHMARK_REPORT_PACKAGE_FIELDS - set(report))
    if missing:
        raise ValueError(f"benchmark_report_package is missing required fields: {missing}")
    if report["schema_version"] != BENCHMARK_REPORT_PACKAGE_SCHEMA_VERSION:
        raise ValueError(f"unsupported benchmark_report_package schema: {report['schema_version']!r}")
    report_package_id = require_string(report, "report_package_id")
    benchmark_id = require_string(report, "benchmark_id")
    run_manifest_id = require_string(report, "run_manifest_id")
    gate_report_id = require_string(report, "gate_report_id")
    metric_bundle_manifest_id = require_string(report, "metric_bundle_manifest_id")
    if report["evidence_class"] != BENCHMARK_REPORT_PACKAGE_CONTRACT_EVIDENCE_CLASS:
        raise ValueError(f"benchmark_report_package evidence_class must be {BENCHMARK_REPORT_PACKAGE_CONTRACT_EVIDENCE_CLASS}")
    if report["claim_classification"] != BENCHMARK_REPORT_PACKAGE_ONLY_CLAIM_CLASSIFICATION:
        raise ValueError(
            f"benchmark_report_package claim_classification must be {BENCHMARK_REPORT_PACKAGE_ONLY_CLAIM_CLASSIFICATION}"
        )
    baselines = require_string_list(report, "baselines")
    if len(set(baselines)) != len(baselines):
        raise ValueError("baselines must contain unique strings")

    controls = report["controls"]
    if not isinstance(controls, dict):
        raise ValueError("controls must be an object")
    reject_unknown_fields(controls, BENCHMARK_REPORT_CONTROLS_FIELDS, "controls")
    missing_controls = sorted(BENCHMARK_REPORT_CONTROLS_FIELDS - set(controls))
    if missing_controls:
        raise ValueError(f"controls is missing required fields: {missing_controls}")
    positive_controls = require_string_list(controls, "positive_controls")
    negative_controls = require_string_list(controls, "negative_controls")
    if set(positive_controls) & set(negative_controls):
        raise ValueError("positive_controls and negative_controls must be disjoint")

    statistical_metadata = validate_statistical_metadata(report["statistics"])

    gate_results = report["gate_results"]
    if not isinstance(gate_results, list) or not gate_results:
        raise ValueError("gate_results must be a non-empty list")
    gate_ids: set[str] = set()
    for gate_result in gate_results:
        if not isinstance(gate_result, dict):
            raise ValueError("gate_results must contain objects")
        reject_unknown_fields(gate_result, GATE_RESULT_FIELDS, "benchmark_report gate_result")
        missing_gate = sorted(GATE_RESULT_FIELDS - set(gate_result))
        if missing_gate:
            raise ValueError(f"benchmark_report gate_result is missing required fields: {missing_gate}")
        gate_id = require_string(gate_result, "gate_id")
        if gate_id in gate_ids:
            raise ValueError(f"duplicate gate_id in benchmark_report_package: {gate_id}")
        gate_ids.add(gate_id)
        require_string(gate_result, "gate_name")
        require_gate_scalar(gate_result, "threshold")
        require_gate_scalar(gate_result, "observed_value")
        status = require_string(gate_result, "status")
        if status not in ALLOWED_GATE_STATUSES:
            raise ValueError(f"unsupported gate status: {status!r}")
        require_string(gate_result, "justification")
        if require_bool(gate_result, "blocks_claims") is not True:
            raise ValueError(f"benchmark report gate must block claims when unresolved or failing: {gate_id}")
    missing_gates = sorted(REQUIRED_GATE_IDS - gate_ids)
    if missing_gates:
        raise ValueError(f"benchmark_report_package is missing required gates: {missing_gates}")
    unknown_gates = sorted(gate_ids - REQUIRED_GATE_IDS)
    if unknown_gates:
        raise ValueError(f"benchmark_report_package contains unsupported gates: {unknown_gates}")

    metric_bundle_refs = require_string_list(report, "metric_bundle_refs")
    if metric_bundle_manifest_id not in metric_bundle_refs:
        raise ValueError("metric_bundle_refs must include metric_bundle_manifest_id")

    failure_taxonomy = report["failure_taxonomy"]
    if not isinstance(failure_taxonomy, list) or not failure_taxonomy:
        raise ValueError("failure_taxonomy must be a non-empty list")
    failure_ids: set[str] = set()
    for failure in failure_taxonomy:
        if not isinstance(failure, dict):
            raise ValueError("failure_taxonomy must contain objects")
        reject_unknown_fields(failure, BENCHMARK_REPORT_FAILURE_FIELDS, "failure_taxonomy entry")
        missing_failure = sorted(BENCHMARK_REPORT_FAILURE_FIELDS - set(failure))
        if missing_failure:
            raise ValueError(f"failure_taxonomy entry is missing required fields: {missing_failure}")
        failure_id = require_string(failure, "failure_id")
        if failure_id in failure_ids:
            raise ValueError(f"duplicate failure_id: {failure_id}")
        failure_ids.add(failure_id)
        require_string(failure, "severity")
        require_string(failure, "trigger")
        require_string(failure, "response")
    validate_limitations(report["limitations"])
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "contract_kind": "benchmark_report_package",
        "report_package_id": report_package_id,
        "benchmark_id": benchmark_id,
        "run_manifest_id": run_manifest_id,
        "gate_report_id": gate_report_id,
        "metric_bundle_manifest_id": metric_bundle_manifest_id,
        "baseline_count": len(baselines),
        "gate_count": len(gate_results),
        "failure_count": len(failure_taxonomy),
        "cluster_unit": statistical_metadata["cluster_unit"],
        "valid": True,
    }


def default_manifest_id(run_manifest: dict[str, Any], prefix: str) -> str:
    run_manifest_id = require_string(run_manifest, "run_manifest_id")
    marker = "run_manifest_"
    if run_manifest_id.startswith(marker):
        return f"{prefix}_{run_manifest_id[len(marker):]}"
    return f"{prefix}_{run_manifest_id}"


def emitted_statistical_metadata(*, effect_size: str = "dcor") -> dict[str, Any]:
    return {
        "permutation_count": 10000,
        "bootstrap_count": 10000,
        "correction": "bonferroni",
        "alpha": 0.025,
        "effect_size": effect_size,
        "cluster_unit": CLUSTER_UNIT,
    }


def build_emitted_artifact_manifest(
    *,
    run_manifest: dict[str, Any],
    schema_version: str,
    evidence_class: str,
    manifest_id: str,
    cluster_manifest_hash: str,
    split_role: str,
    hook_point: str,
    normalization: str,
    artifact_uri: str,
    sha256: str,
    effect_size: str = "dcor",
) -> dict[str, Any]:
    manifest = {
        "schema_version": schema_version,
        "manifest_id": manifest_id,
        "benchmark_id": require_string(run_manifest, "benchmark_id"),
        "run_manifest_id": require_string(run_manifest, "run_manifest_id"),
        "evidence_class": evidence_class,
        "claim_classification": ARTIFACT_MANIFEST_ONLY_CLAIM_CLASSIFICATION,
        "model_ref": run_manifest["model_ref"],
        "frame_policy": run_manifest["frame_policy"],
        "split_manifest_id": require_string(run_manifest, "split_manifest_id"),
        "cluster_manifest_hash": cluster_manifest_hash,
        "split_role": split_role,
        "hook_point": hook_point,
        "normalization": normalization,
        "artifact_uri": artifact_uri,
        "sha256": sha256,
        "storage_class": "external_lab_reference",
        "statistical_metadata": emitted_statistical_metadata(effect_size=effect_size),
        "limitations": [
            "benchmark-emitted metadata manifest only; not benchmark evidence by itself",
            "declares external lab artifact identity without storing prompts, activations, logits, tensors, or model outputs in Git",
            "requires benchmark report validation before use in research or product claims",
        ],
    }
    validate_artifact_manifest(
        manifest,
        schema_version=schema_version,
        evidence_class=evidence_class,
        contract_kind="activation_manifest" if schema_version == ACTIVATION_MANIFEST_SCHEMA_VERSION else "behavior_manifest",
    )
    return manifest


def build_emitted_metric_bundle_manifest(
    *,
    run_manifest: dict[str, Any],
    manifest_id: str,
    activation_manifest_id: str,
    behavior_manifest_id: str,
    cluster_manifest_hash: str,
    split_role: str,
    artifact_uri: str,
    sha256: str,
) -> dict[str, Any]:
    manifest = {
        "schema_version": METRIC_BUNDLE_MANIFEST_SCHEMA_VERSION,
        "manifest_id": manifest_id,
        "benchmark_id": require_string(run_manifest, "benchmark_id"),
        "run_manifest_id": require_string(run_manifest, "run_manifest_id"),
        "evidence_class": METRIC_BUNDLE_MANIFEST_CONTRACT_EVIDENCE_CLASS,
        "claim_classification": METRIC_BUNDLE_MANIFEST_ONLY_CLAIM_CLASSIFICATION,
        "model_ref": run_manifest["model_ref"],
        "frame_policy": run_manifest["frame_policy"],
        "split_manifest_id": require_string(run_manifest, "split_manifest_id"),
        "cluster_manifest_hash": cluster_manifest_hash,
        "split_role": split_role,
        "activation_manifest_id": activation_manifest_id,
        "behavior_manifest_id": behavior_manifest_id,
        "metric_families": sorted(REQUIRED_METRIC_FAMILIES),
        "baselines": DEFAULT_BENCHMARK_BASELINES,
        "statistical_metadata": emitted_statistical_metadata(effect_size="dcor"),
        "artifact_uri": artifact_uri,
        "sha256": sha256,
        "storage_class": "external_lab_reference",
        "limitations": [
            "benchmark-emitted metric bundle manifest only; not benchmark evidence by itself",
            "declares external lab artifact identity without storing metric arrays, bootstrap samples, prompt text, activations, logits, or model outputs in Git",
            "requires benchmark report validation before use in research or product claims",
        ],
    }
    validate_metric_bundle_manifest(manifest)
    return manifest


def build_emitted_benchmark_report_package(
    *,
    run_manifest: dict[str, Any],
    gate_report: dict[str, Any],
    report_package_id: str,
    metric_bundle_manifest_id: str,
) -> dict[str, Any]:
    package = {
        "schema_version": BENCHMARK_REPORT_PACKAGE_SCHEMA_VERSION,
        "report_package_id": report_package_id,
        "benchmark_id": require_string(run_manifest, "benchmark_id"),
        "run_manifest_id": require_string(run_manifest, "run_manifest_id"),
        "gate_report_id": require_string(run_manifest, "gate_report_id"),
        "metric_bundle_manifest_id": metric_bundle_manifest_id,
        "evidence_class": BENCHMARK_REPORT_PACKAGE_CONTRACT_EVIDENCE_CLASS,
        "claim_classification": BENCHMARK_REPORT_PACKAGE_ONLY_CLAIM_CLASSIFICATION,
        "baselines": DEFAULT_BENCHMARK_BASELINES,
        "controls": {
            "positive_controls": DEFAULT_POSITIVE_CONTROLS,
            "negative_controls": DEFAULT_NEGATIVE_CONTROLS,
        },
        "statistics": emitted_statistical_metadata(effect_size="dcor"),
        "gate_results": gate_report["gate_results"],
        "metric_bundle_refs": [metric_bundle_manifest_id],
        "failure_taxonomy": DEFAULT_FAILURE_TAXONOMY,
        "limitations": [
            "benchmark-emitted report package contract only; not benchmark evidence by itself",
            "declares report boundary, baselines, controls, statistics, gates, metric references, and failure taxonomy without storing generated outputs in Git",
            "does not validate Projection Shadow, topology recovery, behavior alignment, H1, H2, or steering claims unless populated by a validated benchmark runner",
        ],
    }
    validate_benchmark_report_package(package)
    return package


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def build_emitted_manifest_set(
    *,
    run_manifest_path: Path,
    gate_report_path: Path,
    output_dir: Path,
    cluster_manifest_hash: str,
    split_role: str,
    activation_artifact_uri: str,
    activation_sha256: str,
    behavior_artifact_uri: str,
    behavior_sha256: str,
    metric_bundle_artifact_uri: str,
    metric_bundle_sha256: str,
    activation_hook_point: str = "residual_stream",
    behavior_hook_point: str = "final_token_logits",
    normalization: str = "none",
) -> dict[str, str]:
    run_manifest = load_json(run_manifest_path)
    gate_report = load_json(gate_report_path)
    validate_benchmark_run_manifest(run_manifest, base_dir=run_manifest_path.parent)
    validate_gate_report(gate_report)
    if gate_report["gate_report_id"] != run_manifest["gate_report_id"]:
        raise ValueError("gate report ID must match run manifest gate_report_id")

    activation_manifest_id = default_manifest_id(run_manifest, "activation_manifest")
    behavior_manifest_id = default_manifest_id(run_manifest, "behavior_manifest")
    metric_bundle_manifest_id = default_manifest_id(run_manifest, "metric_bundle_manifest")
    report_package_id = default_manifest_id(run_manifest, "benchmark_report_package")

    activation_manifest = build_emitted_artifact_manifest(
        run_manifest=run_manifest,
        schema_version=ACTIVATION_MANIFEST_SCHEMA_VERSION,
        evidence_class=ACTIVATION_MANIFEST_CONTRACT_EVIDENCE_CLASS,
        manifest_id=activation_manifest_id,
        cluster_manifest_hash=cluster_manifest_hash,
        split_role=split_role,
        hook_point=activation_hook_point,
        normalization=normalization,
        artifact_uri=activation_artifact_uri,
        sha256=activation_sha256,
        effect_size="dcor",
    )
    behavior_manifest = build_emitted_artifact_manifest(
        run_manifest=run_manifest,
        schema_version=BEHAVIOR_MANIFEST_SCHEMA_VERSION,
        evidence_class=BEHAVIOR_MANIFEST_CONTRACT_EVIDENCE_CLASS,
        manifest_id=behavior_manifest_id,
        cluster_manifest_hash=cluster_manifest_hash,
        split_role=split_role,
        hook_point=behavior_hook_point,
        normalization=normalization,
        artifact_uri=behavior_artifact_uri,
        sha256=behavior_sha256,
        effect_size="dcor",
    )
    metric_bundle_manifest = build_emitted_metric_bundle_manifest(
        run_manifest=run_manifest,
        manifest_id=metric_bundle_manifest_id,
        activation_manifest_id=activation_manifest_id,
        behavior_manifest_id=behavior_manifest_id,
        cluster_manifest_hash=cluster_manifest_hash,
        split_role=split_role,
        artifact_uri=metric_bundle_artifact_uri,
        sha256=metric_bundle_sha256,
    )
    report_package = build_emitted_benchmark_report_package(
        run_manifest=run_manifest,
        gate_report=gate_report,
        report_package_id=report_package_id,
        metric_bundle_manifest_id=metric_bundle_manifest_id,
    )

    paths = {
        "activation_manifest": output_dir / "activation_manifest.json",
        "behavior_manifest": output_dir / "behavior_manifest.json",
        "metric_bundle_manifest": output_dir / "metric_bundle_manifest.json",
        "benchmark_report_package": output_dir / "benchmark_report_package.json",
    }
    write_json(paths["activation_manifest"], activation_manifest)
    write_json(paths["behavior_manifest"], behavior_manifest)
    write_json(paths["metric_bundle_manifest"], metric_bundle_manifest)
    write_json(paths["benchmark_report_package"], report_package)
    validate_benchmark_contract_collection(
        [
            run_manifest_path,
            gate_report_path,
            paths["activation_manifest"],
            paths["behavior_manifest"],
            paths["metric_bundle_manifest"],
            paths["benchmark_report_package"],
        ]
    )
    return {name: str(path) for name, path in paths.items()}


def default_run_manifest_id(benchmark_id: str) -> str:
    suffix = "_local_benchmark_v0"
    if benchmark_id.endswith(suffix):
        return f"run_manifest_{benchmark_id.removesuffix(suffix)}_contract_v0"
    return f"run_manifest_{benchmark_id}_contract"


def find_model(registry: dict[str, Any], model_key: str) -> dict[str, Any]:
    models = registry.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("model registry must contain a non-empty models list")
    matches = [model for model in models if isinstance(model, dict) and model.get("model_key") == model_key]
    if len(matches) != 1:
        raise ValueError(f"model registry must contain exactly one model for model_key {model_key!r}")
    return matches[0]


def find_smoke_suite_pair(suite_spec: dict[str, Any], model_key: str) -> dict[str, Any]:
    pairs = suite_spec.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("smoke suite spec must contain a non-empty pairs list")
    matches = [pair for pair in pairs if isinstance(pair, dict) and pair.get("model_key") == model_key]
    if len(matches) != 1:
        raise ValueError(f"smoke suite spec must contain exactly one pair for model_key {model_key!r}")
    return matches[0]


def artifact_ref(artifact_kind: str, artifact_id: str, path: Path, evidence_class: str, output_dir: Path) -> dict[str, str]:
    if not path.exists():
        raise ValueError(f"artifact path does not exist: {path}")
    return {
        "artifact_kind": artifact_kind,
        "artifact_id": artifact_id,
        "path": relative_artifact_path(path, output_dir),
        "sha256": compute_file_sha256(path),
        "evidence_class": evidence_class,
    }


def build_benchmark_run_manifest(
    *,
    model_registry_path: Path,
    model_key: str,
    smoke_suite_spec_path: Path,
    split_manifest_path: Path,
    gate_report_path: Path,
    activation_manifest_path: Path,
    behavior_manifest_path: Path,
    metric_bundle_manifest_path: Path,
    output_path: Path,
    run_manifest_id: str | None = None,
) -> dict[str, Any]:
    model_registry = load_json(model_registry_path)
    smoke_suite_spec = load_json(smoke_suite_spec_path)
    split_manifest = load_json(split_manifest_path)
    gate_report = load_json(gate_report_path)
    activation_manifest = load_json(activation_manifest_path)
    behavior_manifest = load_json(behavior_manifest_path)
    metric_bundle_manifest = load_json(metric_bundle_manifest_path)

    validate_split_assignment_manifest(split_manifest)
    validate_gate_report(gate_report)
    validate_activation_manifest(activation_manifest)
    validate_behavior_manifest(behavior_manifest)
    validate_metric_bundle_manifest(metric_bundle_manifest)

    benchmark_id = require_string(split_manifest, "benchmark_id")
    if require_string(gate_report, "benchmark_id") != benchmark_id:
        raise ValueError("split manifest and gate report benchmark_id values must match")
    resolved_run_manifest_id = run_manifest_id or default_run_manifest_id(benchmark_id)
    if require_string(metric_bundle_manifest, "run_manifest_id") != resolved_run_manifest_id:
        raise ValueError("metric bundle run_manifest_id must match generated run_manifest_id")

    model = find_model(model_registry, model_key)
    smoke_pair = find_smoke_suite_pair(smoke_suite_spec, model_key)
    model_id = require_string(model, "model_id")
    model_revision = require_string(model, "revision")
    layer_indices = require_layer_indices(smoke_pair, "expected_layer_indices")
    if require_string(smoke_pair, "model_id") != model_id:
        raise ValueError("smoke suite pair model_id must match model registry model_id")
    if require_layer_indices(model, "default_layer_indices") != layer_indices:
        raise ValueError("smoke suite expected_layer_indices must match model registry default_layer_indices")

    output_dir = output_path.parent
    manifest = {
        "schema_version": BENCHMARK_RUN_MANIFEST_SCHEMA_VERSION,
        "run_manifest_id": resolved_run_manifest_id,
        "benchmark_id": benchmark_id,
        "evidence_class": BENCHMARK_RUN_MANIFEST_CONTRACT_EVIDENCE_CLASS,
        "claim_classification": RUN_MANIFEST_ONLY_CLAIM_CLASSIFICATION,
        "model_ref": {
            "registry_id": require_string(model_registry, "registry_id"),
            "model_key": model_key,
            "model_id": model_id,
            "model_revision": model_revision,
        },
        "frame_policy": {
            "layer_indices": layer_indices,
            "token_position": "final_token",
            "distance_metrics": ["cosine_distance", "euclidean_distance"],
            "aggregation": "mean_final_token_state",
        },
        "split_manifest_id": require_string(split_manifest, "split_manifest_id"),
        "gate_report_id": require_string(gate_report, "gate_report_id"),
        "artifact_refs": [
            artifact_ref(
                "model_registry",
                require_string(model_registry, "registry_id"),
                model_registry_path,
                require_string(model_registry, "evidence_class"),
                output_dir,
            ),
            artifact_ref(
                "split_assignment_manifest",
                require_string(split_manifest, "split_manifest_id"),
                split_manifest_path,
                require_string(split_manifest, "evidence_class"),
                output_dir,
            ),
            artifact_ref(
                "gate_report",
                require_string(gate_report, "gate_report_id"),
                gate_report_path,
                require_string(gate_report, "evidence_class"),
                output_dir,
            ),
            artifact_ref(
                "smoke_suite_spec",
                require_string(smoke_suite_spec, "suite_id"),
                smoke_suite_spec_path,
                require_string(smoke_suite_spec, "evidence_class"),
                output_dir,
            ),
            artifact_ref(
                "activation_manifest",
                require_string(activation_manifest, "manifest_id"),
                activation_manifest_path,
                require_string(activation_manifest, "evidence_class"),
                output_dir,
            ),
            artifact_ref(
                "behavior_manifest",
                require_string(behavior_manifest, "manifest_id"),
                behavior_manifest_path,
                require_string(behavior_manifest, "evidence_class"),
                output_dir,
            ),
            artifact_ref(
                "metric_bundle_manifest",
                require_string(metric_bundle_manifest, "manifest_id"),
                metric_bundle_manifest_path,
                require_string(metric_bundle_manifest, "evidence_class"),
                output_dir,
            ),
        ],
        "limitations": [
            "benchmark run manifest contract only; not benchmark evidence",
            "references exploratory smoke-suite contracts and contract-only split/gate fixtures",
            "does not validate Projection Shadow, topology recovery, steering, H1, or H2 claims",
            "does not include raw prompts, activations, tensors, model outputs, or generated artifact payloads",
        ],
    }
    validate_benchmark_run_manifest(manifest, base_dir=output_dir)
    return manifest


def validate_benchmark_contract_payload(payload: dict[str, Any], *, path: Path) -> dict[str, Any]:
    schema_version = payload.get("schema_version")
    if schema_version == SPLIT_ASSIGNMENT_SCHEMA_VERSION:
        report = validate_split_assignment_manifest(payload)
    elif schema_version == GATE_REPORT_SCHEMA_VERSION:
        report = validate_gate_report(payload)
    elif schema_version == BENCHMARK_RUN_MANIFEST_SCHEMA_VERSION:
        report = validate_benchmark_run_manifest(payload, base_dir=path.parent)
    elif schema_version == ACTIVATION_MANIFEST_SCHEMA_VERSION:
        report = validate_activation_manifest(payload)
    elif schema_version == BEHAVIOR_MANIFEST_SCHEMA_VERSION:
        report = validate_behavior_manifest(payload)
    elif schema_version == METRIC_BUNDLE_MANIFEST_SCHEMA_VERSION:
        report = validate_metric_bundle_manifest(payload)
    elif schema_version == BENCHMARK_REPORT_PACKAGE_SCHEMA_VERSION:
        report = validate_benchmark_report_package(payload)
    else:
        raise ValueError(f"unsupported benchmark contract schema at {path}: {schema_version!r}")
    report["path"] = str(path)
    return report


def validate_benchmark_contract_path(path: Path) -> dict[str, Any]:
    return validate_benchmark_contract_payload(load_json(path), path=path)


def validate_artifact_manifest_against_run(artifact_manifest: dict[str, Any], run_manifest: dict[str, Any]) -> None:
    for field in ("benchmark_id", "split_manifest_id"):
        if artifact_manifest[field] != run_manifest[field]:
            raise ValueError(f"artifact manifest {field} does not match run manifest {field}")
    if artifact_manifest["model_ref"] != run_manifest["model_ref"]:
        raise ValueError("artifact manifest model_ref does not match run manifest model_ref")
    if artifact_manifest["frame_policy"] != run_manifest["frame_policy"]:
        raise ValueError("artifact manifest frame_policy does not match run manifest frame_policy")


def validate_metric_bundle_manifest_against_artifacts(
    metric_bundle_manifest: dict[str, Any], artifact_manifests_by_id: dict[str, dict[str, Any]]
) -> None:
    activation_manifest_id = require_string(metric_bundle_manifest, "activation_manifest_id")
    behavior_manifest_id = require_string(metric_bundle_manifest, "behavior_manifest_id")
    activation_manifest = artifact_manifests_by_id.get(activation_manifest_id)
    if activation_manifest is None or activation_manifest.get("schema_version") != ACTIVATION_MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"metric bundle references missing activation_manifest_id: {activation_manifest_id}")
    behavior_manifest = artifact_manifests_by_id.get(behavior_manifest_id)
    if behavior_manifest is None or behavior_manifest.get("schema_version") != BEHAVIOR_MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"metric bundle references missing behavior_manifest_id: {behavior_manifest_id}")


def validate_benchmark_contract_collection(paths: list[Path]) -> dict[str, Any]:
    payloads = [(path, load_json(path)) for path in paths]
    reports = [validate_benchmark_contract_payload(payload, path=path) for path, payload in payloads]
    run_manifests: dict[str, dict[str, Any]] = {}
    artifact_manifests: list[dict[str, Any]] = []
    artifact_manifests_by_id: dict[str, dict[str, Any]] = {}
    metric_bundle_manifests: list[dict[str, Any]] = []
    metric_bundle_manifests_by_id: dict[str, dict[str, Any]] = {}
    gate_reports: dict[str, dict[str, Any]] = {}
    benchmark_report_packages: list[dict[str, Any]] = []
    for _, payload in payloads:
        schema_version = payload.get("schema_version")
        if schema_version == BENCHMARK_RUN_MANIFEST_SCHEMA_VERSION:
            run_manifest_id = require_string(payload, "run_manifest_id")
            if run_manifest_id in run_manifests:
                raise ValueError(f"duplicate run_manifest_id in collection: {run_manifest_id}")
            run_manifests[run_manifest_id] = payload
        elif schema_version == GATE_REPORT_SCHEMA_VERSION:
            gate_report_id = require_string(payload, "gate_report_id")
            if gate_report_id in gate_reports:
                raise ValueError(f"duplicate gate_report_id in collection: {gate_report_id}")
            gate_reports[gate_report_id] = payload
        elif schema_version in {ACTIVATION_MANIFEST_SCHEMA_VERSION, BEHAVIOR_MANIFEST_SCHEMA_VERSION}:
            artifact_manifests.append(payload)
            manifest_id = require_string(payload, "manifest_id")
            artifact_manifests_by_id[manifest_id] = payload
        elif schema_version == METRIC_BUNDLE_MANIFEST_SCHEMA_VERSION:
            metric_bundle_manifests.append(payload)
            manifest_id = require_string(payload, "manifest_id")
            if manifest_id in metric_bundle_manifests_by_id:
                raise ValueError(f"duplicate metric bundle manifest_id in collection: {manifest_id}")
            metric_bundle_manifests_by_id[manifest_id] = payload
        elif schema_version == BENCHMARK_REPORT_PACKAGE_SCHEMA_VERSION:
            benchmark_report_packages.append(payload)
    for artifact_manifest in artifact_manifests:
        run_manifest_id = require_string(artifact_manifest, "run_manifest_id")
        run_manifest = run_manifests.get(run_manifest_id)
        if run_manifest is None:
            raise ValueError(f"artifact manifest references missing run_manifest_id: {run_manifest_id}")
        validate_artifact_manifest_against_run(artifact_manifest, run_manifest)
    for metric_bundle_manifest in metric_bundle_manifests:
        run_manifest_id = require_string(metric_bundle_manifest, "run_manifest_id")
        run_manifest = run_manifests.get(run_manifest_id)
        if run_manifest is None:
            raise ValueError(f"metric bundle references missing run_manifest_id: {run_manifest_id}")
        validate_artifact_manifest_against_run(metric_bundle_manifest, run_manifest)
        validate_metric_bundle_manifest_against_artifacts(metric_bundle_manifest, artifact_manifests_by_id)
    for benchmark_report_package in benchmark_report_packages:
        run_manifest_id = require_string(benchmark_report_package, "run_manifest_id")
        run_manifest = run_manifests.get(run_manifest_id)
        if run_manifest is None:
            raise ValueError(f"benchmark report references missing run_manifest_id: {run_manifest_id}")
        if benchmark_report_package["benchmark_id"] != run_manifest["benchmark_id"]:
            raise ValueError("benchmark report benchmark_id does not match run manifest benchmark_id")
        if benchmark_report_package["gate_report_id"] != run_manifest["gate_report_id"]:
            raise ValueError("benchmark report gate_report_id does not match run manifest gate_report_id")
        if benchmark_report_package["gate_report_id"] not in gate_reports:
            raise ValueError(f"benchmark report references missing gate_report_id: {benchmark_report_package['gate_report_id']}")
        metric_bundle_manifest_id = require_string(benchmark_report_package, "metric_bundle_manifest_id")
        metric_bundle_manifest = metric_bundle_manifests_by_id.get(metric_bundle_manifest_id)
        if metric_bundle_manifest is None:
            raise ValueError(f"benchmark report references missing metric_bundle_manifest_id: {metric_bundle_manifest_id}")
        if metric_bundle_manifest["run_manifest_id"] != run_manifest_id:
            raise ValueError("benchmark report metric bundle does not reference the same run_manifest_id")
        run_metric_ref = next(
            (
                artifact_ref
                for artifact_ref in run_manifest["artifact_refs"]
                if artifact_ref["artifact_kind"] == "metric_bundle_manifest"
            ),
            None,
        )
        if run_metric_ref is None or run_metric_ref["artifact_id"] != metric_bundle_manifest_id:
            raise ValueError("benchmark report metric_bundle_manifest_id does not match run manifest artifact ref")
    return {
        "schema_version": COLLECTION_VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "contracts": reports,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate benchmark contract and artifact manifest JSON files.")
    parser.add_argument("paths", nargs="+", help="Benchmark contract JSON files to validate.")
    args = parser.parse_args(argv)
    report = validate_benchmark_contract_collection([Path(path) for path in args.paths])
    emit_validation_result(report)


def validate_report_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a contract-only benchmark report package JSON file.")
    parser.add_argument("report_package", type=Path, help="Benchmark report package JSON file to validate.")
    args = parser.parse_args(argv)
    report = validate_benchmark_report_package(load_json(args.report_package))
    report["path"] = str(args.report_package)
    emit_validation_result(report)


def build_emitted_manifests_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build metadata-only benchmark-emitted manifest contracts.")
    parser.add_argument("--run-manifest", required=True, type=Path, help="Benchmark run manifest JSON path.")
    parser.add_argument("--gate-report", required=True, type=Path, help="Gate report JSON path.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for emitted manifest JSON files.")
    parser.add_argument("--cluster-manifest-hash", required=True, help="Cluster manifest sha256 for the emitted artifacts.")
    parser.add_argument("--split-role", default="PRIMARY_EVALUATION", help="Split role for the emitted artifacts.")
    parser.add_argument("--activation-artifact-uri", required=True, help="External lab:// activation artifact URI.")
    parser.add_argument("--activation-sha256", required=True, help="External activation artifact sha256.")
    parser.add_argument("--behavior-artifact-uri", required=True, help="External lab:// behavior artifact URI.")
    parser.add_argument("--behavior-sha256", required=True, help="External behavior artifact sha256.")
    parser.add_argument("--metric-bundle-artifact-uri", required=True, help="External lab:// metric bundle artifact URI.")
    parser.add_argument("--metric-bundle-sha256", required=True, help="External metric bundle artifact sha256.")
    parser.add_argument("--activation-hook-point", default="residual_stream")
    parser.add_argument("--behavior-hook-point", default="final_token_logits")
    parser.add_argument("--normalization", default="none")
    args = parser.parse_args(argv)
    paths = build_emitted_manifest_set(
        run_manifest_path=args.run_manifest,
        gate_report_path=args.gate_report,
        output_dir=args.output_dir,
        cluster_manifest_hash=args.cluster_manifest_hash,
        split_role=args.split_role,
        activation_artifact_uri=args.activation_artifact_uri,
        activation_sha256=args.activation_sha256,
        behavior_artifact_uri=args.behavior_artifact_uri,
        behavior_sha256=args.behavior_sha256,
        metric_bundle_artifact_uri=args.metric_bundle_artifact_uri,
        metric_bundle_sha256=args.metric_bundle_sha256,
        activation_hook_point=args.activation_hook_point,
        behavior_hook_point=args.behavior_hook_point,
        normalization=args.normalization,
    )
    print(json.dumps(paths, indent=2, sort_keys=True))


def build_run_manifest_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a contract-only benchmark run manifest.")
    parser.add_argument("--model-registry", required=True, type=Path, help="Model registry JSON path.")
    parser.add_argument("--model-key", required=True, help="Model key from the registry and smoke suite spec.")
    parser.add_argument("--smoke-suite-spec", required=True, type=Path, help="Smoke suite spec JSON path.")
    parser.add_argument("--split-manifest", required=True, type=Path, help="Split assignment manifest JSON path.")
    parser.add_argument("--gate-report", required=True, type=Path, help="Gate report JSON path.")
    parser.add_argument("--activation-manifest", required=True, type=Path, help="Activation manifest JSON path.")
    parser.add_argument("--behavior-manifest", required=True, type=Path, help="Behavior manifest JSON path.")
    parser.add_argument("--metric-bundle-manifest", required=True, type=Path, help="Metric bundle manifest JSON path.")
    parser.add_argument("--output", required=True, type=Path, help="Output benchmark run manifest JSON path.")
    parser.add_argument("--run-manifest-id", help="Optional run manifest ID override.")
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_benchmark_run_manifest(
        model_registry_path=args.model_registry,
        model_key=args.model_key,
        smoke_suite_spec_path=args.smoke_suite_spec,
        split_manifest_path=args.split_manifest,
        gate_report_path=args.gate_report,
        activation_manifest_path=args.activation_manifest,
        behavior_manifest_path=args.behavior_manifest,
        metric_bundle_manifest_path=args.metric_bundle_manifest,
        output_path=args.output,
        run_manifest_id=args.run_manifest_id,
    )
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
