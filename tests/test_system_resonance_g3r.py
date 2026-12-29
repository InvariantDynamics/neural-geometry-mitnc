from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from neural_geometry.prompt_sets import load_prompt_set
from neural_geometry.system_resonance_g3r import (
    ordered_target_metric_vector,
    package_symlinks,
    prospective_split_assignment,
    validate_protocol,
    write_json_atomic_new,
)


def sample_protocol() -> dict:
    return {
        "schema_version": "neural-prospective-dry-run-protocol.v0.1",
        "protocol_id": "pythia410m-g3r-prospective-producer-dry-run.v0.1",
        "contract_status": "frozen_before_dry_run_generation",
        "evidence_stage": "E1",
        "claim_classification": "producer_conformance_only_not_reducibility_evidence",
        "source_query_contract": {
            "path": "protocols/query.json",
            "sha256": "1" * 64,
            "contract_id": "query.v0.1",
        },
        "producer_binding": {
            "repository": "git@example.invalid:neural-geometry.git",
            "model_key": "pythia410m",
            "model_id": "EleutherAI/pythia-410m-deduped",
            "model_revision": "c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
            "source_layer_index": 12,
            "target_layer_index": 24,
            "replay_start_layer_exclusive": 12,
            "replay_end_layer_inclusive": 24,
            "token_position": "final_token",
            "hook_point": "residual_stream",
            "aggregation": "mean_final_token_state",
        },
        "dry_run_boundary": {
            "role": "schema_and_replay_dry_run_only",
            "group_id_namespace": "g3r_schema_dry_run",
            "groups": [
                {
                    "group_id": "g3r_schema_dry_run__weekdays_v0",
                    "prompt_set_id": "weekdays_v0",
                    "control_role": "positive_schema_probe",
                },
                {
                    "group_id": "g3r_schema_dry_run__weekdays_shuffled_labels_v0",
                    "prompt_set_id": "weekdays_shuffled_labels_v0",
                    "control_role": "shuffled_label_schema_probe",
                },
            ],
            "permanently_excluded_from_shortcut_training": True,
            "permanently_excluded_from_shortcut_calibration": True,
            "permanently_excluded_from_primary_evaluation": True,
            "permanently_excluded_from_replication": True,
            "primary_or_replication_generation_authorized": False,
            "shortcut_training_authorized": False,
            "scientific_gating_authorized": False,
        },
        "split_assignment_contract": {
            "assignment_unit": "concept_exemplar_template_seed_cluster",
            "algorithm": "sha256(split_salt + ':' + group_id) modulo 100",
            "split_salt": "systems-resonance-pythia410m-g2-v0.1",
            "assignment_locked_before_model_load": True,
            "prospective_ranges": [
                {"role": "shortcut_training", "lower_inclusive": 0, "upper_exclusive": 60},
                {"role": "shortcut_calibration", "lower_inclusive": 60, "upper_exclusive": 75},
                {"role": "primary_evaluation", "lower_inclusive": 75, "upper_exclusive": 90},
                {"role": "replication", "lower_inclusive": 90, "upper_exclusive": 100},
            ],
            "dry_run_assignment_disposition": "record_computed_role_then_permanently_exclude_group",
        },
        "observer_record_contract": {
            "record_schema_version": "sno.system_resonance_observer_record.v0.1",
            "required_fields": ["group_id"],
            "prohibited_field_patterns": ["layer24", "target", "label", "logit"],
            "prompt_text_persisted": False,
        },
        "target_record_contract": {
            "record_schema_version": "sno.system_resonance_target_record.v0.1",
            "metric_adapter_schema_version": "sno.metric_adapter_contract.v0",
            "metric_namespace": "canonical_sno_metrics_v0",
            "metric_family_order": [
                "projection_shadow",
                "structural_observability",
                "local_geometry_distortion",
                "observer_metric_error",
            ],
            "component_mapping": [
                {"metric_family": "projection_shadow", "canonical_metric_id": "PS"},
                {"metric_family": "structural_observability", "canonical_metric_id": "SO"},
                {"metric_family": "local_geometry_distortion", "canonical_metric_id": "LGD"},
                {"metric_family": "observer_metric_error", "canonical_metric_id": "PSE"},
            ],
            "independent_generation_marker": "full_model_forward_target_generated_before_direct_replay",
            "metric_semantics_disposition": "implemented_v0_adapter_semantics_for_instrument_conformance_only",
            "formal_v1_or_domain_validity_claim_authorized": False,
        },
        "baseline_replay_contract": {
            "record_schema_version": "sno.system_resonance_baseline_replay_record.v0.1",
            "baseline_id": "direct-layer12-to24-transformer-replay.v0.1",
            "private_fields": ["full_sequence_layer12_residual_state"],
            "state_max_absolute_error_tolerance": 0.0001,
            "ordered_metric_vector_max_absolute_error_tolerance": 0.0001,
            "target_fields_available_to_shortcut": False,
            "baseline_private_fields_available_to_shortcut": False,
        },
        "cost_contract": {},
        "provenance_contract": {},
        "operations_contract": {},
        "gate_policy": {
            "required_checks": [f"check-{index}" for index in range(10)],
            "warning_conditions": [],
            "pass_status": "producer_conformance_dry_run_passed",
            "fail_status": "producer_conformance_dry_run_failed",
            "pass_requires_every_required_check": True,
            "warnings_do_not_suppress_retained_findings": True,
            "cli_exit_code_pass": 0,
            "cli_exit_code_gate_failure": 2,
            "cli_exit_code_invalid_execution": 1,
        },
        "claims_not_supported": ["No shortcut claim."],
        "stop_conditions": ["Stop before primary data."],
    }


def test_protocol_preserves_e1_boundary_and_reserved_groups() -> None:
    validation = validate_protocol(sample_protocol())

    assert validation["valid"] is True
    assert validation["group_ids"] == [
        "g3r_schema_dry_run__weekdays_v0",
        "g3r_schema_dry_run__weekdays_shuffled_labels_v0",
    ]
    assert validation["metric_family_order"][-1] == "observer_metric_error"


def test_protocol_rejects_shortcut_or_primary_authorization() -> None:
    protocol = copy.deepcopy(sample_protocol())
    protocol["dry_run_boundary"]["shortcut_training_authorized"] = True

    with pytest.raises(ValueError, match="shortcut_training_authorized=false"):
        validate_protocol(protocol)


def test_protocol_rejects_weakened_replay_tolerance() -> None:
    protocol = copy.deepcopy(sample_protocol())
    protocol["baseline_replay_contract"]["state_max_absolute_error_tolerance"] = 0.01

    with pytest.raises(ValueError, match="weakened replay tolerance"):
        validate_protocol(protocol)


def test_split_assignment_is_deterministic_and_permanently_excluded() -> None:
    protocol = sample_protocol()
    first = prospective_split_assignment(
        "g3r_schema_dry_run__weekdays_v0",
        protocol["split_assignment_contract"],
    )
    second = prospective_split_assignment(
        "g3r_schema_dry_run__weekdays_v0",
        protocol["split_assignment_contract"],
    )

    assert first == second
    assert 0 <= first["bucket"] < 100
    assert first["disposition"] == "permanently_excluded_g3r_schema_probe"


def test_ordered_target_vector_is_finite_and_replay_stable() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "weekdays_v0")
    generator = torch.Generator().manual_seed(73021)
    state = torch.randn((7, 3, 16), generator=generator)
    attention_mask = torch.ones((7, 3), dtype=torch.long)

    first, metadata = ordered_target_metric_vector(
        full_sequence_state=state,
        attention_mask=attention_mask,
        prompt_set=prompt_set,
        protocol=sample_protocol(),
    )
    second, _ = ordered_target_metric_vector(
        full_sequence_state=state.clone(),
        attention_mask=attention_mask,
        prompt_set=prompt_set,
        protocol=sample_protocol(),
    )

    assert first == second
    assert len(first) == 4
    assert all(torch.isfinite(torch.tensor(first)))
    assert metadata["canonical_metric_ids"] == ["PS", "SO", "LGD", "PSE"]
    assert metadata["claim_classification"].endswith("not_metric_validity")


def test_package_symlink_scan_precedes_content_reads(tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text('{"secret": true}\n', encoding="utf-8")
    package = tmp_path / "package"
    package.mkdir()
    (package / "package_manifest.json").symlink_to(outside)

    assert package_symlinks(package) == ["package_manifest.json"]


def test_atomic_json_writer_refuses_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "validation.json"
    write_json_atomic_new(output, {"valid": True})

    with pytest.raises(FileExistsError, match="refuse to overwrite"):
        write_json_atomic_new(output, {"valid": False})

    assert output.read_text(encoding="utf-8").endswith("\n")
