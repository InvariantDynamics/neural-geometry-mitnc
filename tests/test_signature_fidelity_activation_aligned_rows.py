from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.cyclic_tomology_open_registry import OPEN_REGISTRY_CLAIM_CLASSIFICATION, OPEN_REGISTRY_SCHEMA_VERSION
from neural_geometry.signature_fidelity_activation_aligned_rows import (
    ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION,
    build_activation_aligned_rows_dataset,
    main,
    validate_activation_aligned_rows_dataset,
    validate_main,
)
from neural_geometry.signature_fidelity_activation_aligned_rows_contract import (
    ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION,
    READINESS_AUXILIARY_TARGET_NAME,
    build_activation_aligned_rows_contract,
)
from neural_geometry.signature_fidelity_activation_aligned_target_feasibility import (
    build_activation_aligned_target_feasibility_report,
)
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
    SHARED_TARGET_KIND,
    SHARED_TARGET_NAME,
    build_activation_target_alignment_contract,
)
from neural_geometry.signature_fidelity_dataset import (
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
    source_registry_hash = "a" * 64
    return {
        "row_id": f"signature_fidelity__signature_{index}",
        "source_signature_id": f"signature_{index}",
        "source_registry_sha256": source_registry_hash,
        "row_provenance_hash": f"metadata_hash_{index}",
        "model_key": "pythia410m",
        "prompt_set_id": prompt_set_id,
        "concept_family": "fixture_family",
        "leakage_group_id": f"{source_registry_hash[:16]}__pythia410m__{prompt_set_id}__fixture_family",
        "split_role": split_role,
        "feature_family_values": {
            "structural_signature": {"best_full_r2": 0.6 + index * 0.1},
            "compatibility": {"top_compatibility": 0.7 + index * 0.05, "compatible_frame_count": 1},
            "residual": {"best_unexplained_residual_share": 0.1 * index},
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


def metadata_dataset() -> dict[str, Any]:
    rows = [
        metadata_row(index=0, prompt_set_id="weekdays_v0", label="current_frame_compatible", split_role="METRIC_TRAINING"),
        metadata_row(index=1, prompt_set_id="months_v0", label="ambiguous_frame_compatibility", split_role="CALIBRATION"),
        metadata_row(index=2, prompt_set_id="letters_v0", label="novel_or_unmodeled_signature", split_role="PRIMARY_EVALUATION"),
    ]
    return {
        "schema_version": SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": SIGNATURE_FIDELITY_DATASET_EVIDENCE_CLASS,
        "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
        "dataset_id": "signature_fidelity_dataset_fixture",
        "source_registry_schema_version": OPEN_REGISTRY_SCHEMA_VERSION,
        "source_registry_claim_classification": OPEN_REGISTRY_CLAIM_CLASSIFICATION,
        "source_registry_sha256": "a" * 64,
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
            "allowed_split_roles": ["CALIBRATION", "METRIC_TRAINING", "PRIMARY_EVALUATION", "REPLICATION", "UNASSIGNED"],
            "leakage_group_fields": ["source_registry_sha256", "model_key", "prompt_set_id", "concept_family"],
            "random_row_splits_allowed": False,
        },
        "rows": rows,
        "limitations": ["fixture metadata dataset; not benchmark evidence"],
    }


def activation_row(*, index: int, prompt_set_key: str, readiness_label: str, split_role: str) -> dict[str, Any]:
    identity = {
        "source_activation_extraction_report_id": "activation_report_fixture",
        "source_extractor_contract_id": "extractor_contract_fixture",
        "source_activation_dataset_manifest_id": "activation_manifest_fixture",
        "benchmark_id": "cyclic_weekday_month_v0",
        "run_manifest_id": "run_manifest_fixture",
        "split_manifest_id": "split_manifest_fixture",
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


def activation_rows_dataset(*, unmatched: bool = False) -> dict[str, Any]:
    prompt_keys = ["weekdays_v0", "months_v0", "letters_v0"]
    if unmatched:
        prompt_keys[2] = "unmatched_letters_v0"
    rows = [
        activation_row(index=0, prompt_set_key=prompt_keys[0], readiness_label="aggregate_summary_with_metric_context", split_role="METRIC_TRAINING"),
        activation_row(index=1, prompt_set_key=prompt_keys[1], readiness_label="aggregate_summary_without_metric_context", split_role="CALIBRATION"),
        activation_row(index=2, prompt_set_key=prompt_keys[2], readiness_label="insufficient_evidence", split_role="PRIMARY_EVALUATION"),
    ]
    return {
        "schema_version": SOURCE_ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": ACTIVATION_ROWS_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
        "dataset_id": "activation_rows_fixture" if not unmatched else "activation_rows_unmatched_fixture",
        "source_activation_rows_contract_id": "activation_rows_contract_fixture",
        "source_activation_rows_contract_schema_version": ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION,
        "source_activation_rows_contract_claim_classification": ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
        "source_activation_extraction_report_id": "activation_report_fixture",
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
            "allowed_split_roles": ["CALIBRATION", "METRIC_TRAINING", "PRIMARY_EVALUATION", "REPLICATION", "UNASSIGNED"],
            "leakage_group_fields": REQUIRED_LEAKAGE_GROUP_FIELDS,
            "random_row_splits_allowed": False,
            "grouped_split_required_for_evidence_facing_comparisons": True,
        },
        "baseline_registry": [],
        "rows": rows,
        "limitations": ["fixture activation rows dataset; not benchmark evidence"],
    }


def source_bundle(*, unmatched: bool = False) -> dict[str, dict[str, Any]]:
    metadata = metadata_dataset()
    activation = activation_rows_dataset(unmatched=unmatched)
    target_alignment = build_activation_target_alignment_contract(
        metadata_dataset=metadata,
        activation_rows_dataset=activation,
    )
    feasibility = build_activation_aligned_target_feasibility_report(
        metadata_dataset=metadata,
        activation_rows_dataset=activation,
        target_alignment_contract=target_alignment,
    )
    contract = build_activation_aligned_rows_contract(aligned_target_feasibility_report=feasibility)
    return {
        "metadata": metadata,
        "activation": activation,
        "target_alignment": target_alignment,
        "feasibility": feasibility,
        "contract": contract,
    }


def test_aligned_rows_emitter_joins_metadata_target_and_preserves_readiness_auxiliary() -> None:
    bundle = source_bundle()
    dataset = build_activation_aligned_rows_dataset(
        aligned_rows_contract=bundle["contract"],
        aligned_target_feasibility_report=bundle["feasibility"],
        metadata_dataset=bundle["metadata"],
        activation_rows_dataset=bundle["activation"],
    )
    validation = validate_activation_aligned_rows_dataset(
        dataset,
        aligned_rows_contract=bundle["contract"],
        aligned_target_feasibility_report=bundle["feasibility"],
        metadata_dataset=bundle["metadata"],
        activation_rows_dataset=bundle["activation"],
    )

    first_row = dataset["rows"][0]
    first_activation_row = bundle["activation"]["rows"][0]
    assert dataset["schema_version"] == ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION
    assert dataset["claim_classification"] == ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION
    assert dataset["target_definition"]["target_name"] == SHARED_TARGET_NAME
    assert dataset["target_definition"]["target_kind"] == SHARED_TARGET_KIND
    assert first_row["target"]["label"] == "current_frame_compatible"
    assert first_row["auxiliary_targets"][READINESS_AUXILIARY_TARGET_NAME] == first_activation_row["target"]
    assert first_row["leakage_group_id"] == first_activation_row["leakage_group_id"]
    assert dataset["a6_gate"]["neural_training_allowed"] is False
    assert validation["valid"] is True


def test_aligned_rows_emitter_rejects_non_feasible_report() -> None:
    bundle = source_bundle(unmatched=True)

    with pytest.raises(ValueError, match="source_feasibility_not_feasible"):
        build_activation_aligned_rows_dataset(
            aligned_rows_contract=bundle["contract"],
            aligned_target_feasibility_report=bundle["feasibility"],
            metadata_dataset=bundle["metadata"],
            activation_rows_dataset=bundle["activation"],
        )


def test_aligned_rows_validator_rejects_readiness_label_as_target() -> None:
    bundle = source_bundle()
    dataset = build_activation_aligned_rows_dataset(
        aligned_rows_contract=bundle["contract"],
        aligned_target_feasibility_report=bundle["feasibility"],
        metadata_dataset=bundle["metadata"],
        activation_rows_dataset=bundle["activation"],
    )
    dataset["rows"][0]["target"]["label"] = "aggregate_summary_with_metric_context"

    validation = validate_activation_aligned_rows_dataset(dataset)

    assert validation["valid"] is False
    assert "row_target_label_not_allowed" in validation["errors"]


def test_aligned_rows_validator_rejects_missing_auxiliary_readiness_target() -> None:
    bundle = source_bundle()
    dataset = build_activation_aligned_rows_dataset(
        aligned_rows_contract=bundle["contract"],
        aligned_target_feasibility_report=bundle["feasibility"],
        metadata_dataset=bundle["metadata"],
        activation_rows_dataset=bundle["activation"],
    )
    dataset["rows"][0]["auxiliary_targets"] = {}

    validation = validate_activation_aligned_rows_dataset(dataset)

    assert validation["valid"] is False
    assert "readiness_auxiliary_target_missing" in validation["errors"]


def test_aligned_rows_validator_rejects_raw_payload_markers() -> None:
    bundle = source_bundle()
    dataset = build_activation_aligned_rows_dataset(
        aligned_rows_contract=bundle["contract"],
        aligned_target_feasibility_report=bundle["feasibility"],
        metadata_dataset=bundle["metadata"],
        activation_rows_dataset=bundle["activation"],
    )
    dataset["hidden_states"] = [[1.0, 2.0]]

    validation = validate_activation_aligned_rows_dataset(dataset)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "hidden_states" in validation["prohibited_key_paths"]


def test_aligned_rows_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bundle = source_bundle()
    metadata_path = tmp_path / "metadata.json"
    activation_path = tmp_path / "activation.json"
    feasibility_path = tmp_path / "feasibility.json"
    contract_path = tmp_path / "contract.json"
    output_path = tmp_path / "aligned_rows.json"
    metadata_path.write_text(json.dumps(bundle["metadata"], indent=2, sort_keys=True) + "\n")
    activation_path.write_text(json.dumps(bundle["activation"], indent=2, sort_keys=True) + "\n")
    feasibility_path.write_text(json.dumps(bundle["feasibility"], indent=2, sort_keys=True) + "\n")
    contract_path.write_text(json.dumps(bundle["contract"], indent=2, sort_keys=True) + "\n")

    main(
        [
            "--repo-root",
            str(Path.cwd()),
            "--aligned-rows-contract",
            str(contract_path),
            "--aligned-target-feasibility-report",
            str(feasibility_path),
            "--metadata-dataset",
            str(metadata_path),
            "--activation-rows-dataset",
            str(activation_path),
            "--output",
            str(output_path),
        ]
    )
    validate_main(
        [
            "--dataset",
            str(output_path),
            "--aligned-rows-contract",
            str(contract_path),
            "--aligned-target-feasibility-report",
            str(feasibility_path),
            "--metadata-dataset",
            str(metadata_path),
            "--activation-rows-dataset",
            str(activation_path),
        ]
    )

    output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in output
    assert payload["row_count"] == 3
    assert payload["rows"][0]["auxiliary_targets"][READINESS_AUXILIARY_TARGET_NAME]["label"] == "aggregate_summary_with_metric_context"


def test_aligned_rows_validation_detects_source_mapping_drift() -> None:
    bundle = source_bundle()
    dataset = build_activation_aligned_rows_dataset(
        aligned_rows_contract=bundle["contract"],
        aligned_target_feasibility_report=bundle["feasibility"],
        metadata_dataset=bundle["metadata"],
        activation_rows_dataset=bundle["activation"],
    )
    drifted = copy.deepcopy(dataset)
    drifted["rows"][1]["auxiliary_targets"][READINESS_AUXILIARY_TARGET_NAME]["label"] = "insufficient_evidence"

    validation = validate_activation_aligned_rows_dataset(
        drifted,
        aligned_rows_contract=bundle["contract"],
        aligned_target_feasibility_report=bundle["feasibility"],
        metadata_dataset=bundle["metadata"],
        activation_rows_dataset=bundle["activation"],
    )

    assert validation["valid"] is False
    assert "source_activation_readiness_target_not_preserved" in validation["errors"]
