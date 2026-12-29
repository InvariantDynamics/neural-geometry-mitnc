from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.signature_fidelity_activation_aligned_rows_contract import (
    ALIGNED_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
    ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION,
    READINESS_AUXILIARY_TARGET_NAME,
    build_activation_aligned_rows_contract,
    main,
    validate_activation_aligned_rows_contract,
    validate_main,
)
from neural_geometry.signature_fidelity_activation_aligned_target_feasibility import (
    ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION,
    ALIGNED_TARGET_FEASIBILITY_EVIDENCE_CLASS,
    ALIGNED_TARGET_FEASIBILITY_SCHEMA_VERSION,
    FEASIBLE_STATUS,
    JOIN_POLICY_ID,
    REQUIRED_CONTROLS as FEASIBILITY_REQUIRED_CONTROLS,
)
from neural_geometry.signature_fidelity_activation_rows import ACTIVATION_ROWS_CLAIM_CLASSIFICATION
from neural_geometry.signature_fidelity_activation_rows_contract import ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION
from neural_geometry.signature_fidelity_activation_target_alignment import (
    ACTIVATION_TARGET_ALIGNMENT_CLAIM_CLASSIFICATION,
    ACTIVATION_TARGET_ALIGNMENT_SCHEMA_VERSION,
    SHARED_TARGET_KIND,
    SHARED_TARGET_NAME,
)
from neural_geometry.signature_fidelity_dataset import (
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
)


SIGNATURE_LABELS = [
    "current_frame_compatible",
    "ambiguous_frame_compatibility",
    "novel_or_unmodeled_signature",
    "insufficient_evidence",
]


def feasibility_report(*, status: str = FEASIBLE_STATUS) -> dict[str, Any]:
    feasible = status == FEASIBLE_STATUS
    return {
        "schema_version": ALIGNED_TARGET_FEASIBILITY_SCHEMA_VERSION,
        "report_id": "aligned_target_feasibility_fixture",
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": ALIGNED_TARGET_FEASIBILITY_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION,
        "source_inputs": {
            "metadata_signature_fidelity_dataset": {
                "dataset_id": "signature_fidelity_dataset_fixture",
                "schema_version": SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
                "claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
                "validation_valid": True,
                "target_name": SHARED_TARGET_NAME,
                "target_kind": "diagnostic_label_from_ostr_status",
                "allowed_labels": SIGNATURE_LABELS,
            },
            "activation_rows_dataset": {
                "dataset_id": "activation_rows_fixture",
                "schema_version": ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
                "claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
                "validation_valid": True,
                "target_name": READINESS_AUXILIARY_TARGET_NAME,
                "target_kind": "diagnostic_label_from_failure_taxonomy_feature_coverage",
                "allowed_labels": [
                    "aggregate_summary_with_metric_context",
                    "aggregate_summary_without_metric_context",
                    "insufficient_evidence",
                ],
            },
            "target_alignment_contract": {
                "contract_id": "target_alignment_contract_fixture",
                "schema_version": ACTIVATION_TARGET_ALIGNMENT_SCHEMA_VERSION,
                "claim_classification": ACTIVATION_TARGET_ALIGNMENT_CLAIM_CLASSIFICATION,
                "validation_valid": True,
                "alignment_status": "blocked_label_space_mismatch",
            },
        },
        "join_feasibility": {
            "status": status,
            "blocking_reasons": [] if feasible else ["activation_rows_unmatched"],
            "join_policy_id": JOIN_POLICY_ID,
            "join_key": {
                "metadata_fields": ["model_key", "prompt_set_id"],
                "activation_fields": ["model_key", "prompt_set_key"],
                "metadata_concept_family_available_but_not_joinable_from_activation_rows": True,
                "duplicate_metadata_keys_block_alignment": True,
                "activation_duplicate_keys_allowed": True,
            },
            "metadata_row_count": 3,
            "activation_row_count": 3,
            "matched_activation_row_count": 3 if feasible else 2,
            "metadata_missing_join_key_row_count": 0,
            "activation_missing_join_key_row_count": 0,
            "unmatched_activation_row_count": 0 if feasible else 1,
            "ambiguous_activation_row_count": 0,
            "duplicate_metadata_join_key_count": 0,
            "metadata_missing_join_key_row_ids": [],
            "activation_missing_join_key_row_ids": [],
            "unmatched_activation_row_ids": [] if feasible else ["activation_row_0"],
            "ambiguous_activation_row_ids": [],
            "duplicate_metadata_join_keys": [],
            "activation_join_key_duplicate_count": 0,
            "matched_target_label_distribution": {"current_frame_compatible": 1, "ambiguous_frame_compatibility": 1, "novel_or_unmodeled_signature": 1},
            "row_level_target_mapping_rendered": False,
        },
        "target_transfer_policy": {
            "status": "target_source_join_feasible" if feasible else "target_source_join_blocked",
            "output_target_name": SHARED_TARGET_NAME,
            "output_target_kind": SHARED_TARGET_KIND,
            "output_allowed_labels": SIGNATURE_LABELS,
            "allowed_target_source": "metadata_signature_fidelity_dataset.rows[].target joined by model_key and prompt_set_id/prompt_set_key",
            "direct_readiness_label_mapping_allowed": False,
            "readiness_target_preserved_as_auxiliary_required": True,
            "row_level_target_mapping_rendered": False,
            "heldout_evaluation_labels_must_not_be_used_for_training": True,
        },
        "a6_gate": {
            "status": "allowed_to_build_aligned_rows_emitter_contract_only" if feasible else "blocked_until_join_feasibility",
            "aligned_rows_emission_contract_allowed": feasible,
            "neural_training_allowed": False,
            "minimum_unblock_condition": "fixture",
        },
        "required_controls": sorted(FEASIBILITY_REQUIRED_CONTROLS),
        "decision_boundary": {"status": "aligned_target_join_feasibility_before_row_reemission"},
        "limitations": [
            "aligned target feasibility report only; not benchmark evidence",
            "does not emit aligned rows or render row-level target mappings",
            "does not permit using activation readiness labels as signature/fidelity labels",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def test_aligned_rows_contract_defines_target_auxiliary_and_a6_gate() -> None:
    report = feasibility_report()
    contract = build_activation_aligned_rows_contract(aligned_target_feasibility_report=report)
    validation = validate_activation_aligned_rows_contract(contract, aligned_target_feasibility_report=report)

    assert contract["claim_classification"] == ALIGNED_ROWS_CONTRACT_CLAIM_CLASSIFICATION
    assert contract["row_schema"]["output_schema_version"] == ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION
    assert contract["target_policy"]["target_name"] == SHARED_TARGET_NAME
    assert contract["target_policy"]["allowed_labels"] == SIGNATURE_LABELS
    assert contract["target_policy"]["direct_readiness_label_mapping_allowed"] is False
    assert READINESS_AUXILIARY_TARGET_NAME in contract["auxiliary_target_policy"]["required_auxiliary_target_names"]
    assert contract["a6_gate"]["status"] == "aligned_rows_emitter_contract_ready"
    assert contract["a6_gate"]["neural_training_allowed"] is False
    assert validation["valid"] is True


def test_aligned_rows_contract_blocks_non_feasible_join_report() -> None:
    report = feasibility_report(status="blocked_activation_rows_unmatched")
    contract = build_activation_aligned_rows_contract(aligned_target_feasibility_report=report)
    validation = validate_activation_aligned_rows_contract(contract, aligned_target_feasibility_report=report)

    assert contract["a6_gate"]["status"] == "blocked_until_feasible_aligned_target_report"
    assert validation["valid"] is False
    assert "source_feasibility_not_feasible" in validation["errors"]


def test_aligned_rows_contract_rejects_readiness_mapping() -> None:
    contract = build_activation_aligned_rows_contract(aligned_target_feasibility_report=feasibility_report())
    contract["target_policy"]["direct_readiness_label_mapping_allowed"] = True

    validation = validate_activation_aligned_rows_contract(contract)

    assert validation["valid"] is False
    assert "direct_readiness_label_mapping_must_be_false" in validation["errors"]


def test_aligned_rows_contract_rejects_missing_auxiliary_readiness_preservation() -> None:
    contract = build_activation_aligned_rows_contract(aligned_target_feasibility_report=feasibility_report())
    contract["auxiliary_target_policy"]["preserve_original_activation_target"] = False

    validation = validate_activation_aligned_rows_contract(contract)

    assert validation["valid"] is False
    assert "original_activation_target_must_be_preserved" in validation["errors"]


def test_aligned_rows_contract_rejects_raw_payload_markers() -> None:
    contract = build_activation_aligned_rows_contract(aligned_target_feasibility_report=feasibility_report())
    contract["hidden_states"] = [[1.0, 2.0]]

    validation = validate_activation_aligned_rows_contract(contract)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "hidden_states" in validation["prohibited_key_paths"]


def test_aligned_rows_contract_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report_path = tmp_path / "aligned_target_feasibility_report.json"
    contract_path = tmp_path / "aligned_rows_contract.json"
    report_path.write_text(json.dumps(feasibility_report(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--aligned-target-feasibility-report",
        str(report_path),
        "--output",
        str(contract_path),
    ])
    validate_main(["--contract", str(contract_path), "--aligned-target-feasibility-report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(contract_path.read_text())
    assert '"valid": true' in output
    assert payload["row_schema"]["output_schema_version"] == ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION
