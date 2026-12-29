from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.cyclic_tomology_open_registry import OPEN_REGISTRY_CLAIM_CLASSIFICATION, OPEN_REGISTRY_SCHEMA_VERSION
from neural_geometry.signature_fidelity_activation_aligned_baseline_observer import (
    ALIGNED_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    ALIGNED_BASELINE_OBSERVER_SCHEMA_VERSION,
    build_aligned_activation_baseline_observer_report,
    main,
    validate_aligned_activation_baseline_observer_report,
    validate_main,
)
from neural_geometry.signature_fidelity_activation_aligned_rows import build_activation_aligned_rows_dataset
from neural_geometry.signature_fidelity_activation_aligned_rows_contract import (
    ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION,
    READINESS_AUXILIARY_TARGET_NAME,
    build_activation_aligned_rows_contract,
)
from neural_geometry.signature_fidelity_activation_aligned_target_feasibility import build_activation_aligned_target_feasibility_report
from neural_geometry.signature_fidelity_activation_extractor_contract import REQUIRED_FEATURE_FAMILIES
from neural_geometry.signature_fidelity_activation_rows import (
    ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    ACTIVATION_ROWS_EVIDENCE_CLASS,
    TARGET_LABELS as READINESS_LABELS,
    leakage_group_id as activation_leakage_group_id,
    stable_hash as activation_stable_hash,
)
from neural_geometry.signature_fidelity_activation_rows_contract import (
    ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
    ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION,
    ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
    ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION as SOURCE_ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
    REQUIRED_LEAKAGE_GROUP_FIELDS,
)
from neural_geometry.signature_fidelity_activation_target_alignment import (
    SHARED_TARGET_NAME,
    build_activation_target_alignment_contract,
)
from neural_geometry.signature_fidelity_dataset import (
    ALLOWED_SPLIT_ROLES,
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_EVIDENCE_CLASS,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
)


SIGNATURE_LABELS = [
    "current_frame_compatible",
    "ambiguous_frame_compatibility",
    "novel_or_unmodeled_signature",
    "insufficient_evidence",
]


def metadata_row(*, index: int, prompt_set_id: str, label: str, split_role: str) -> dict[str, Any]:
    source_registry_hash = "b" * 64
    return {
        "row_id": f"signature_fidelity__signature_{index}",
        "source_signature_id": f"signature_{index}",
        "source_registry_sha256": source_registry_hash,
        "row_provenance_hash": f"metadata_hash_{index}",
        "model_key": "pythia410m",
        "prompt_set_id": prompt_set_id,
        "concept_family": "aligned_fixture_family",
        "leakage_group_id": f"{source_registry_hash[:16]}__pythia410m__{prompt_set_id}__aligned_fixture_family",
        "split_role": split_role,
        "feature_family_values": {
            "structural_signature": {"best_full_r2": 0.55 + index * 0.1},
            "compatibility": {"top_compatibility": 0.65 + index * 0.05, "compatible_frame_count": 1},
            "residual": {"best_unexplained_residual_share": 0.08 * index},
            "open_set": {"open_set_status": f"status_{index}", "novelty_reasons": []},
        },
        "target": {
            "target_name": SHARED_TARGET_NAME,
            "target_kind": "diagnostic_label_from_ostr_status",
            "label": label,
            "source_open_set_status": f"status_{index}",
            "label_source": "open_tomology_registry.structural_signatures[].open_set_status",
            "not_ground_truth": True,
        },
        "uncertainty": {"confidence": "low", "abstain_from_authority": True},
        "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    }


def metadata_dataset(*, leaky_split: bool = False) -> dict[str, Any]:
    eval_prompt = "train_current" if leaky_split else "eval_current"
    rows = [
        metadata_row(index=0, prompt_set_id="train_current", label="current_frame_compatible", split_role="METRIC_TRAINING"),
        metadata_row(index=1, prompt_set_id="train_ambiguous", label="ambiguous_frame_compatibility", split_role="METRIC_TRAINING"),
        metadata_row(index=2, prompt_set_id=eval_prompt, label="current_frame_compatible", split_role="PRIMARY_EVALUATION"),
        metadata_row(index=3, prompt_set_id="eval_novel", label="novel_or_unmodeled_signature", split_role="PRIMARY_EVALUATION"),
    ]
    return {
        "schema_version": SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": SIGNATURE_FIDELITY_DATASET_EVIDENCE_CLASS,
        "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
        "dataset_id": "signature_fidelity_aligned_baseline_metadata_fixture",
        "source_registry_schema_version": OPEN_REGISTRY_SCHEMA_VERSION,
        "source_registry_claim_classification": OPEN_REGISTRY_CLAIM_CLASSIFICATION,
        "source_registry_sha256": "b" * 64,
        "row_count": len(rows),
        "feature_families": ["structural_signature", "compatibility", "residual", "open_set"],
        "target_definition": {
            "target_name": SHARED_TARGET_NAME,
            "target_kind": "diagnostic_label_from_ostr_status",
            "label_source": "open_tomology_registry.structural_signatures[].open_set_status",
            "allowed_labels": SIGNATURE_LABELS,
            "not_ground_truth": True,
        },
        "split_policy": {
            "split_strategy": "fixture_grouped_splits",
            "allowed_split_roles": sorted(ALLOWED_SPLIT_ROLES),
            "leakage_group_fields": ["source_registry_sha256", "model_key", "prompt_set_id", "concept_family"],
            "random_row_splits_allowed": False,
        },
        "rows": rows,
        "limitations": ["fixture metadata dataset; not benchmark evidence"],
    }


def activation_row(*, index: int, prompt_set_key: str, readiness_label: str, split_role: str) -> dict[str, Any]:
    identity = {
        "source_activation_extraction_report_id": "activation_report_aligned_fixture",
        "source_extractor_contract_id": "extractor_contract_aligned_fixture",
        "source_activation_dataset_manifest_id": "activation_manifest_aligned_fixture",
        "benchmark_id": "cyclic_weekday_month_v0",
        "run_manifest_id": "run_manifest_aligned_fixture",
        "split_manifest_id": "split_manifest_aligned_fixture",
        "split_role": split_role,
        "model_key": "pythia410m",
        "prompt_set_key": prompt_set_key,
        "layer_index": 12 + index,
        "unit_scope": "final_token",
        "feature_family_version": ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
    }
    provenance_hash = activation_stable_hash(identity)
    return {
        "row_id": f"signature_fidelity_activation_row_{provenance_hash[:16]}",
        "row_provenance_hash": provenance_hash,
        "leakage_group_id": activation_leakage_group_id(identity),
        **identity,
        "feature_family_values": {family: {"summary_value": float(index + 1)} for family in sorted(REQUIRED_FEATURE_FAMILIES)},
        "target": {
            "target_name": READINESS_AUXILIARY_TARGET_NAME,
            "target_kind": "diagnostic_label_from_failure_taxonomy_feature_coverage",
            "label": readiness_label,
            "label_source": "activation_extraction_report.summary_rows[].feature_family_values coverage",
            "not_ground_truth": True,
        },
        "uncertainty": {"confidence": "very_low", "abstain_from_authority": True},
        "claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    }


def activation_rows_dataset(*, leaky_split: bool = False) -> dict[str, Any]:
    eval_prompt = "train_current" if leaky_split else "eval_current"
    rows = [
        activation_row(index=0, prompt_set_key="train_current", readiness_label="aggregate_summary_with_metric_context", split_role="METRIC_TRAINING"),
        activation_row(index=1, prompt_set_key="train_ambiguous", readiness_label="aggregate_summary_without_metric_context", split_role="METRIC_TRAINING"),
        activation_row(index=2, prompt_set_key=eval_prompt, readiness_label="aggregate_summary_with_metric_context", split_role="PRIMARY_EVALUATION"),
        activation_row(index=3, prompt_set_key="eval_novel", readiness_label="insufficient_evidence", split_role="PRIMARY_EVALUATION"),
    ]
    return {
        "schema_version": SOURCE_ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": ACTIVATION_ROWS_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
        "dataset_id": "activation_rows_aligned_baseline_fixture",
        "source_activation_rows_contract_id": "activation_rows_contract_aligned_fixture",
        "source_activation_rows_contract_schema_version": ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION,
        "source_activation_rows_contract_claim_classification": ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
        "source_activation_extraction_report_id": "activation_report_aligned_fixture",
        "source_activation_extraction_report_schema_version": "sno.signature_fidelity_activation_extraction_report.v0",
        "source_activation_extraction_report_claim_classification": "activation_extraction_report_not_benchmark_claim",
        "source_activation_extraction_report_package_schema_version": "sno.signature_fidelity_activation_extraction_report_package.v0",
        "source_activation_extraction_report_package_claim_classification": "activation_extraction_report_package_not_benchmark_claim",
        "row_count": len(rows),
        "feature_family_version": ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
        "feature_families": sorted(REQUIRED_FEATURE_FAMILIES),
        "target_definition": {
            "target_name": READINESS_AUXILIARY_TARGET_NAME,
            "target_kind": "diagnostic_label_from_failure_taxonomy_feature_coverage",
            "allowed_labels": READINESS_LABELS,
            "label_source": "activation_extraction_report.summary_rows[].feature_family_values coverage",
            "not_ground_truth": True,
        },
        "split_policy": {
            "split_strategy": "fixture_grouped_splits",
            "allowed_split_roles": sorted(ALLOWED_SPLIT_ROLES),
            "leakage_group_fields": REQUIRED_LEAKAGE_GROUP_FIELDS,
            "random_row_splits_allowed": False,
            "grouped_split_required_for_evidence_facing_comparisons": True,
        },
        "baseline_registry": [],
        "rows": rows,
        "limitations": ["fixture activation rows dataset; not benchmark evidence"],
    }


def aligned_dataset(*, leaky_split: bool = False) -> dict[str, Any]:
    metadata = metadata_dataset(leaky_split=leaky_split)
    activation = activation_rows_dataset(leaky_split=leaky_split)
    target_alignment = build_activation_target_alignment_contract(metadata_dataset=metadata, activation_rows_dataset=activation)
    feasibility = build_activation_aligned_target_feasibility_report(
        metadata_dataset=metadata,
        activation_rows_dataset=activation,
        target_alignment_contract=target_alignment,
    )
    contract = build_activation_aligned_rows_contract(aligned_target_feasibility_report=feasibility)
    return build_activation_aligned_rows_dataset(
        aligned_rows_contract=contract,
        aligned_target_feasibility_report=feasibility,
        metadata_dataset=metadata,
        activation_rows_dataset=activation,
    )


def test_aligned_activation_baseline_observer_report_is_metadata_safe_and_blocks_a6() -> None:
    report = build_aligned_activation_baseline_observer_report(aligned_dataset())
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == ALIGNED_BASELINE_OBSERVER_SCHEMA_VERSION
    assert report["claim_classification"] == ALIGNED_BASELINE_OBSERVER_CLAIM_CLASSIFICATION
    assert report["source_dataset_schema_version"] == ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION
    assert report["scope"]["mode"] == "declared_train_eval_split"
    assert report["scope"]["random_row_splits_used"] is False
    assert report["a6_gate"]["neural_training_allowed"] is False
    assert {baseline["baseline_id"] for baseline in report["baselines"]} == {
        "majority_class",
        "linear_ridge_ovr_aligned",
        "nearest_centroid_activation_aligned",
        "abstention_policy",
    }
    assert {control["control_id"] for control in report["negative_controls"]} == {
        "shuffled_labels",
        "randomized_features",
        "feature_family_ablation",
        "split_role_permutation_rejection",
        "metadata_only_baseline_comparison",
    }
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized
    assert validate_aligned_activation_baseline_observer_report(report)["valid"] is True


def test_aligned_activation_baseline_observer_reports_required_metrics() -> None:
    report = build_aligned_activation_baseline_observer_report(aligned_dataset())
    baselines = {baseline["baseline_id"]: baseline for baseline in report["baselines"]}

    majority = baselines["majority_class"]["result"]
    ridge = baselines["linear_ridge_ovr_aligned"]["result"]
    centroid = baselines["nearest_centroid_activation_aligned"]["result"]
    abstention = baselines["abstention_policy"]["result"]

    assert majority["constant_prediction"] == "ambiguous_frame_compatibility"
    assert ridge["accuracy"] is not None
    assert ridge["macro_f1"] is not None
    assert ridge["multiclass_brier_score"] is not None
    assert ridge["feature_count"] > 0
    assert ridge["weights_rendered"] is False
    assert centroid["trained_label_count"] == 2
    assert abstention["abstained_count"] == 2
    assert abstention["coverage"] == 0.0


def test_aligned_activation_baseline_observer_negative_controls_are_declared() -> None:
    report = build_aligned_activation_baseline_observer_report(aligned_dataset())
    controls = {control["control_id"]: control for control in report["negative_controls"]}

    assert controls["shuffled_labels"]["status"] == "run"
    assert controls["randomized_features"]["status"] == "run"
    assert controls["feature_family_ablation"]["status"] == "run"
    assert len(controls["feature_family_ablation"]["ablations"]) == len(REQUIRED_FEATURE_FAMILIES)
    assert controls["split_role_permutation_rejection"]["status"] == "rejected"
    assert controls["metadata_only_baseline_comparison"]["status"] == "required_for_a5f"


def test_aligned_activation_baseline_observer_validator_rejects_leaky_split() -> None:
    dataset = aligned_dataset()
    dataset["rows"][2]["leakage_group_id"] = dataset["rows"][0]["leakage_group_id"]
    report = build_aligned_activation_baseline_observer_report(dataset)
    validation = validate_aligned_activation_baseline_observer_report(report)

    assert validation["valid"] is False
    assert "train_eval_leakage_group_overlap" in validation["errors"]


def test_aligned_activation_baseline_observer_validator_rejects_random_split_marker() -> None:
    report = build_aligned_activation_baseline_observer_report(aligned_dataset())
    report["scope"]["random_row_splits_used"] = True

    validation = validate_aligned_activation_baseline_observer_report(report)

    assert validation["valid"] is False
    assert "random_row_splits_must_not_be_used" in validation["errors"]


def test_aligned_activation_baseline_observer_validator_rejects_raw_payload_markers() -> None:
    report = build_aligned_activation_baseline_observer_report(aligned_dataset())
    report["hidden_states"] = [[1.0, 2.0]]

    validation = validate_aligned_activation_baseline_observer_report(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "hidden_states" in validation["prohibited_key_paths"]


def test_aligned_activation_baseline_observer_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "aligned_rows.json"
    report_path = tmp_path / "aligned_baseline_observer_report.json"
    dataset_path.write_text(json.dumps(aligned_dataset(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output",
        str(report_path),
    ])
    validate_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["scope"]["mode"] == "declared_train_eval_split"
