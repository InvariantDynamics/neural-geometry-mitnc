from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.signature_fidelity_activation_aligned_target_feasibility import (
    ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION,
    FEASIBLE_STATUS,
    build_activation_aligned_target_feasibility_report,
    main,
    validate_activation_aligned_target_feasibility_report,
    validate_main,
)
from neural_geometry.signature_fidelity_activation_rows import (
    ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    ACTIVATION_ROWS_EVIDENCE_CLASS,
    leakage_group_id,
    stable_hash,
)
from neural_geometry.signature_fidelity_activation_rows_contract import (
    ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
    ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION,
    ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
    ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
    REQUIRED_LEAKAGE_GROUP_FIELDS,
    REQUIRED_ROW_IDENTITY_FIELDS,
)
from neural_geometry.signature_fidelity_activation_target_alignment import build_activation_target_alignment_contract
from neural_geometry.signature_fidelity_dataset import (
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_EVIDENCE_CLASS,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    stable_hash as metadata_stable_hash,
)


SIGNATURE_LABELS = [
    "current_frame_compatible",
    "ambiguous_frame_compatibility",
    "novel_or_unmodeled_signature",
    "insufficient_evidence",
]


def metadata_dataset() -> dict[str, Any]:
    rows = []
    for index, label in enumerate(SIGNATURE_LABELS[:3]):
        source = {"source_signature_id": f"signature_{index}", "source_registry_sha256": "a" * 64, "source_refs": {}}
        prompt_set_id = f"prompt_set_{index}"
        rows.append(
            {
                "row_id": f"signature_fidelity__signature_{index}",
                "source_signature_id": f"signature_{index}",
                "source_registry_sha256": "a" * 64,
                "row_provenance_hash": metadata_stable_hash(source),
                "model_key": "pythia-fixture",
                "prompt_set_id": prompt_set_id,
                "concept_family": f"fixture_family_{index}",
                "leakage_group_id": f"metadata_group_{index}",
                "split_role": "METRIC_TRAINING" if index < 2 else "PRIMARY_EVALUATION",
                "feature_family_values": {"structural_signature": {}, "compatibility": {}, "residual": {}, "open_set": {}},
                "target": {
                    "target_name": "diagnostic_signature_fidelity_class",
                    "target_kind": "diagnostic_label_from_ostr_status",
                    "label": label,
                    "label_source": "fixture",
                    "not_ground_truth": True,
                },
                "uncertainty": {"abstain_from_authority": True},
                "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
            }
        )
    return {
        "schema_version": SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": SIGNATURE_FIDELITY_DATASET_EVIDENCE_CLASS,
        "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
        "dataset_id": "signature_fidelity_dataset_fixture",
        "source_registry_schema_version": "sno.cyclic_tomology_open_registry.v0",
        "source_registry_claim_classification": "diagnostic_not_benchmark_claim",
        "source_registry_sha256": "a" * 64,
        "row_count": len(rows),
        "feature_families": ["structural_signature", "compatibility", "residual", "open_set"],
        "target_definition": {
            "target_name": "diagnostic_signature_fidelity_class",
            "target_kind": "diagnostic_label_from_ostr_status",
            "label_source": "fixture",
            "allowed_labels": SIGNATURE_LABELS,
            "not_ground_truth": True,
        },
        "split_policy": {"random_row_splits_allowed": False},
        "baseline_registry": [],
        "rows": rows,
        "limitations": ["metadata-only derivative dataset contract over OSTR signatures; not benchmark evidence"],
    }


def activation_row(index: int) -> dict[str, Any]:
    identity = {
        "source_activation_extraction_report_id": "activation_report_fixture",
        "source_extractor_contract_id": "activation_extractor_fixture",
        "source_activation_dataset_manifest_id": "activation_manifest_fixture",
        "benchmark_id": "benchmark_fixture",
        "run_manifest_id": "run_fixture",
        "split_manifest_id": "split_fixture",
        "split_role": "METRIC_TRAINING" if index < 2 else "PRIMARY_EVALUATION",
        "model_key": "pythia-fixture",
        "prompt_set_key": f"prompt_set_{index}",
        "layer_index": 12,
        "unit_scope": "distance_unit_state_summary",
        "feature_family_version": ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
    }
    provenance_hash = stable_hash({field: identity.get(field) for field in REQUIRED_ROW_IDENTITY_FIELDS})
    label = "aggregate_summary_with_metric_context" if index != 1 else "aggregate_summary_without_metric_context"
    return {
        "row_id": f"signature_fidelity_activation_row_{provenance_hash[:16]}",
        "row_provenance_hash": provenance_hash,
        "leakage_group_id": leakage_group_id(identity),
        **identity,
        "feature_family_values": {
            "activation_norm_summary": {"count": 2, "mean": 1.0},
            "activation_centering_summary": {"centroid_norm": 0.5},
            "pairwise_distance_summary": {"pair_count": 1},
            "neighborhood_preservation_summary": {},
            "declared_edge_distance_summary": {},
            "behavior_hit_rate_summary": {"row_count": 2},
            "metric_bundle_gate_summary": {"metric_family_count": 2},
        },
        "target": {
            "target_name": "diagnostic_activation_summary_readiness_class",
            "target_kind": "diagnostic_label_from_failure_taxonomy_feature_coverage",
            "label": label,
            "label_source": "fixture",
            "not_ground_truth": True,
        },
        "uncertainty": {"abstain_from_authority": True, "confidence": "very_low"},
        "claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    }


def activation_dataset() -> dict[str, Any]:
    rows = [activation_row(index) for index in range(3)]
    return {
        "schema_version": ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": ACTIVATION_ROWS_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
        "dataset_id": "activation_rows_fixture",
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
        "feature_families": sorted(rows[0]["feature_family_values"]),
        "target_definition": {
            "target_name": "diagnostic_activation_summary_readiness_class",
            "target_kind": "diagnostic_label_from_failure_taxonomy_feature_coverage",
            "allowed_labels": [
                "aggregate_summary_with_metric_context",
                "aggregate_summary_without_metric_context",
                "insufficient_evidence",
            ],
            "label_source": "fixture",
            "not_ground_truth": True,
        },
        "split_policy": {
            "random_row_splits_allowed": False,
            "grouped_split_required_for_evidence_facing_comparisons": True,
            "leakage_group_fields": REQUIRED_LEAKAGE_GROUP_FIELDS,
        },
        "baseline_registry": [],
        "rows": rows,
        "limitations": ["activation-backed aggregate row dataset; not benchmark evidence"],
    }


def alignment_contract(metadata: dict[str, Any], activation: dict[str, Any]) -> dict[str, Any]:
    return build_activation_target_alignment_contract(metadata_dataset=metadata, activation_rows_dataset=activation)


def test_aligned_target_feasibility_allows_emitter_contract_only_for_unique_join() -> None:
    metadata = metadata_dataset()
    activation = activation_dataset()
    report = build_activation_aligned_target_feasibility_report(
        metadata_dataset=metadata,
        activation_rows_dataset=activation,
        target_alignment_contract=alignment_contract(metadata, activation),
    )
    validation = validate_activation_aligned_target_feasibility_report(
        report,
        metadata_dataset=metadata,
        activation_rows_dataset=activation,
        target_alignment_contract=alignment_contract(metadata, activation),
    )

    assert report["claim_classification"] == ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION
    assert report["join_feasibility"]["status"] == FEASIBLE_STATUS
    assert report["join_feasibility"]["matched_activation_row_count"] == 3
    assert report["target_transfer_policy"]["direct_readiness_label_mapping_allowed"] is False
    assert report["target_transfer_policy"]["readiness_target_preserved_as_auxiliary_required"] is True
    assert report["a6_gate"]["status"] == "allowed_to_build_aligned_rows_emitter_contract_only"
    assert report["a6_gate"]["neural_training_allowed"] is False
    assert validation["valid"] is True


def test_aligned_target_feasibility_blocks_unmatched_activation_rows() -> None:
    metadata = metadata_dataset()
    activation = activation_dataset()
    metadata["rows"][0]["prompt_set_id"] = "metadata_prompt_set_without_activation_match"
    report = build_activation_aligned_target_feasibility_report(
        metadata_dataset=metadata,
        activation_rows_dataset=activation,
        target_alignment_contract=alignment_contract(metadata, activation),
    )

    assert report["join_feasibility"]["status"] == "blocked_activation_rows_unmatched"
    assert report["join_feasibility"]["unmatched_activation_row_count"] == 1
    assert "activation_rows_unmatched" in report["join_feasibility"]["blocking_reasons"]
    assert report["a6_gate"]["status"] == "blocked_until_join_feasibility"


def test_aligned_target_feasibility_blocks_duplicate_metadata_join_key() -> None:
    metadata = metadata_dataset()
    duplicate = dict(metadata["rows"][0])
    duplicate["row_id"] = "signature_fidelity__duplicate"
    duplicate["source_signature_id"] = "signature_duplicate"
    metadata["rows"].append(duplicate)
    metadata["row_count"] = len(metadata["rows"])
    activation = activation_dataset()
    report = build_activation_aligned_target_feasibility_report(
        metadata_dataset=metadata,
        activation_rows_dataset=activation,
        target_alignment_contract=alignment_contract(metadata, activation),
    )

    assert report["join_feasibility"]["status"] == "blocked_metadata_join_key_ambiguous"
    assert report["join_feasibility"]["duplicate_metadata_join_key_count"] == 1
    assert report["a6_gate"]["aligned_rows_emission_contract_allowed"] is False


def test_aligned_target_feasibility_validator_rejects_readiness_mapping() -> None:
    metadata = metadata_dataset()
    activation = activation_dataset()
    report = build_activation_aligned_target_feasibility_report(
        metadata_dataset=metadata,
        activation_rows_dataset=activation,
        target_alignment_contract=alignment_contract(metadata, activation),
    )
    report["target_transfer_policy"]["direct_readiness_label_mapping_allowed"] = True

    validation = validate_activation_aligned_target_feasibility_report(report)

    assert validation["valid"] is False
    assert "direct_readiness_label_mapping_must_be_false" in validation["errors"]


def test_aligned_target_feasibility_validator_rejects_raw_payload_markers() -> None:
    metadata = metadata_dataset()
    activation = activation_dataset()
    report = build_activation_aligned_target_feasibility_report(
        metadata_dataset=metadata,
        activation_rows_dataset=activation,
        target_alignment_contract=alignment_contract(metadata, activation),
    )
    report["hidden_states"] = [[1.0, 2.0]]

    validation = validate_activation_aligned_target_feasibility_report(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "hidden_states" in validation["prohibited_key_paths"]


def test_aligned_target_feasibility_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    metadata = metadata_dataset()
    activation = activation_dataset()
    contract = alignment_contract(metadata, activation)
    metadata_path = tmp_path / "metadata_dataset.json"
    activation_path = tmp_path / "activation_rows.json"
    contract_path = tmp_path / "target_alignment_contract.json"
    report_path = tmp_path / "aligned_target_feasibility.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    activation_path.write_text(json.dumps(activation, indent=2, sort_keys=True) + "\n")
    contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--metadata-dataset",
        str(metadata_path),
        "--activation-rows-dataset",
        str(activation_path),
        "--target-alignment-contract",
        str(contract_path),
        "--output",
        str(report_path),
    ])
    validate_main([
        "--report",
        str(report_path),
        "--metadata-dataset",
        str(metadata_path),
        "--activation-rows-dataset",
        str(activation_path),
        "--target-alignment-contract",
        str(contract_path),
    ])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["join_feasibility"]["status"] == FEASIBLE_STATUS
