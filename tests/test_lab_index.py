from __future__ import annotations
# pyright: reportImplicitRelativeImport=false

import json
from pathlib import Path

import pytest

import neural_geometry.lab_index as lab_index_module
from neural_geometry.cyclic_sno_metric_adapter_package import build_adapter_package
from neural_geometry.lab_index import (
    build_lab_index,
    build_lab_report_package,
    dashboard_html,
    dashboard_main,
    main,
    model_card_from_index,
    model_card_main,
    model_card_markdown,
    report_package_main,
    validate_dashboard_content,
    validate_dashboard_file,
    validate_dashboard_main,
    validate_lab_report_package,
    validate_report_package_main,
)
from neural_geometry.signature_fidelity_mfkan_replay import write_replay_sensitivity_package
from neural_geometry.smoke_gpt2 import model_cache_snapshot_path
from test_signature_fidelity_activation_observer_family import family_report
from test_signature_fidelity_activation_observer_gate import gate_report


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "sno_metric_adapter"
FAMILY_MATRIX_PATH = (
    Path(__file__).resolve().parents[1]
    / "protocols/governance/pythia_cyclic_family_disposition_matrix_v1.json"
)
STAGE1_MODEL_KEYS = [
    "pythia70m",
    "pythia160m",
    "pythia410m",
    "pythia1b",
    "pythia1_4b",
    "pythia2_8b",
    "pythia6_9b",
    "pythia12b",
]


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def sample_payload_summary(scan_root: Path, artifact_path: Path) -> Path:
    payload_path = scan_root / "payload_run_summary.json"
    write_json(
        payload_path,
        {
            "schema_version": "sno.cyclic_benchmark_payload_run_summary.v0",
            "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
            "claim_classification": "payload_run_not_benchmark_evidence_until_gated",
            "run_id": "cyclic_payload_test",
            "run_manifest_id": "run_manifest_test",
            "device": "mps",
            "requested_device": "auto",
            "prompt_set_count": 2,
            "activation_tensor_count": 4,
            "behavior_row_count": 10,
            "prompt_text_persisted": False,
            "raw_payloads_in_git": False,
            "model_snapshot_path": "models--EleutherAI--pythia-410m-deduped/snapshots/c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
            "wandb": {
                "attempted": True,
                "mode": "offline",
                "run_id": "wandb-test",
                "prompts_logged": False,
                "raw_activations_logged": False,
                "raw_logits_logged": False,
            },
            "artifacts": {
                "metric_bundle": {"path": str(artifact_path), "sha256": "abc123"},
                "behavior": {"path": str(scan_root / "behavior" / "final_token_layers_12_24.jsonl"), "sha256": "def456"},
            },
        },
    )
    return payload_path


def sample_gate_report(scan_root: Path) -> Path:
    path = scan_root / "computed_gate_report.json"
    write_json(
        path,
        {
            "schema_version": "sno.gate_report.v0",
            "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
            "gate_report_id": "gate_report_test",
            "evidence_class": "BENCHMARK_GATE_REPORT_COMPUTED",
            "claim_classification": "computed_gate_report_not_benchmark_claim",
            "overall_status": "FAIL",
            "human_review_required": True,
            "gate_results": [
                {"gate_id": "G1_CONTRACT_INTEGRITY", "status": "PASS"},
                {"gate_id": "G5_TOPOLOGY_VALIDITY", "status": "FAIL"},
            ],
            "limitations": ["test gate report"],
        },
    )
    return path


def sample_family_diagnostic(scan_root: Path) -> Path:
    path = scan_root / "cyclic_family_diagnostics.json"
    write_json(
        path,
        {
            "schema_version": "sno.cyclic_family_diagnostics.v0",
            "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
            "evidence_class": "CYCLIC_FAMILY_DIAGNOSTIC",
            "claim_classification": "diagnostic_not_benchmark_claim",
            "family_count": 1,
            "families": [
                {
                    "prompt_set_id": "months_v0",
                    "role": "positive_control",
                    "control_category": "positive_control",
                    "structure_type": "cycle",
                    "diagnostic_flags": ["topology_signature_failed"],
                    "passed_g3_neighbor_separation": True,
                    "adjacency_auc": 0.72,
                    "g5_decomposition": {
                        "edge_rank_recovery": {"recall_at_edge_count": 0.5},
                        "exact_graph_signature": {"passed": False},
                    },
                }
            ],
        },
    )
    return path


def sample_behavior_diagnostic(scan_root: Path) -> Path:
    path = scan_root / "cyclic_behavior_diagnostics.json"
    write_json(
        path,
        {
            "schema_version": "sno.cyclic_behavior_diagnostics.v0",
            "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
            "evidence_class": "CYCLIC_BEHAVIOR_DIAGNOSTIC",
            "claim_classification": "diagnostic_not_benchmark_claim",
            "family_count": 1,
            "evaluated_prompt_count": 12,
            "overall_top1_hit_rate": 0.75,
            "overall_top5_hit_rate": 0.83,
            "families": [
                {
                    "prompt_set_id": "months_v0",
                    "role": "positive_control",
                    "operation_type": None,
                    "evaluated_prompt_count": 12,
                    "top1_hit_rate": 0.75,
                    "top3_hit_rate": 0.83,
                    "top5_hit_rate": 0.83,
                }
            ],
        },
    )
    return path


def sample_structure_recovery_report(scan_root: Path) -> Path:
    path = scan_root / "smoke_gpt2_test" / "structure_recovery_report.json"
    write_json(
        path,
        {
            "schema_version": "sno.structure_recovery_report.v0",
            "evidence_class": "EXPLORATORY_STRUCTURE_RECOVERY_SMOKE",
            "run_id": "smoke_gpt2_test",
            "model_id": "EleutherAI/pythia-1b-deduped",
            "model_revision": "7199d8fc61a6d565cd1f3c62bf11525b563e13b2",
            "prompt_set_id": "letters_multitemplate_v0",
            "prompt_set_sha256": "abc123",
            "concept_family": "letter_interval_order_multitemplate",
            "ground_truth_topology": "I",
            "prompt_text_persisted": False,
            "distance_unit_ids": ["label_A", "label_B"],
            "structure": {"type": "line"},
            "exploratory_gate": {"passed": True},
            "layers": [
                {
                    "layer_index": 8,
                    "metrics": {
                        "euclidean_distance": {
                            "observed_spearman": 0.62,
                            "permutation_percentile": 1.0,
                            "p_upper": 0.001,
                            "passed_exploratory_gate": True,
                        }
                    },
                }
            ],
        },
    )
    return path


def sample_smoke_suite_summary(scan_root: Path) -> Path:
    path = scan_root / "generated" / "letters_multitemplate_pythia1b_v0_suite_summary.json"
    write_json(
        path,
        {
            "schema_version": "sno.smoke_suite_summary.v0",
            "evidence_class": "EXPLORATORY_SMOKE_SUITE_SUMMARY",
            "suite_id": "letters_multitemplate_pythia1b_v0_local",
            "passed": True,
            "pair_count": 1,
            "pairs": [
                {
                    "pair_id": "pythia1b_letters_multitemplate_v0",
                    "model_key": "pythia1b",
                    "passed": True,
                    "expected": "positive_passes_control_fails",
                    "layer_policy_matched": True,
                    "positive": {
                        "prompt_set_id": "letters_multitemplate_v0",
                        "exploratory_gate_passed": True,
                        "best_metric": {"layer_index": 8, "metric": "euclidean_distance"},
                    },
                    "control": {
                        "prompt_set_id": "letters_multitemplate_shuffled_labels_v0",
                        "exploratory_gate_passed": False,
                        "best_metric": {"layer_index": 16, "metric": "cosine_distance"},
                    },
                }
            ],
        },
    )
    return path


def sample_mfkan_replay_sensitivity_package(scan_root: Path) -> Path:
    report = {
        "schema_version": "sno.signature_fidelity_mfkan_replay_sensitivity.v0",
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": "SIGNATURE_FIDELITY_REAL_METADATA_MFKAN_REPLAY_SENSITIVITY_DIAGNOSTIC",
        "claim_classification": "real_metadata_mfkan_replay_sensitivity_not_benchmark_claim",
        "source_dataset": {
            "dataset_id": "signature_fidelity_dataset_test",
            "schema_version": "sno.signature_fidelity_dataset.v0",
            "claim_classification": "metadata_dataset_not_benchmark_claim",
            "row_count": 2,
            "split_role_counts": {"METRIC_TRAINING": 1, "PRIMARY_EVALUATION": 1},
        },
        "seeds": ["lab-index-a"],
        "hidden_units": [4],
        "epochs": 4,
        "point_field_k": 1,
        "condition_count": 1,
        "valid_condition_count": 1,
        "invalid_condition_count": 0,
        "passed": True,
        "gate_status_counts": {"insufficient_rows": 1},
        "conditions": [
            {
                "seed": "lab-index-a",
                "hidden_units": 4,
                "epochs": 4,
                "point_field_k": 1,
                "row_count": 2,
                "split_role_counts": {"METRIC_TRAINING": 1, "PRIMARY_EVALUATION": 1},
                "gate_status": "insufficient_rows",
                "gate_passed": False,
                "runner_accuracy": 0.5,
                "runner_brier": 0.25,
                "nearest_centroid_accuracy": 0.5,
                "metadata_ridge_accuracy": 0.5,
                "decision_boundary_status": "real_metadata_replay_only",
                "report_valid": True,
            }
        ],
        "validation_errors": [],
        "decision_boundary": {
            "status": "real_metadata_replay_sensitivity_only",
            "claim_boundary": "real OSTR-derived metadata replay sensitivity only; not activation geometry or benchmark evidence",
        },
        "limitations": ["real metadata-only replay sensitivity over seed and hidden-unit conditions; not benchmark evidence"],
    }
    package_dir = scan_root / "mfkan_replay_sensitivity_package"
    write_replay_sensitivity_package(report, package_dir)
    return package_dir / "manifest.json"


def sample_activation_extraction_report(scan_root: Path) -> Path:
    path = scan_root / "activation_extraction_report.json"
    write_json(
        path,
        {
            "schema_version": "sno.signature_fidelity_activation_extraction_report.v0",
            "report_id": "signature_fidelity_activation_extraction_report_test",
            "evidence_class": "SIGNATURE_FIDELITY_ACTIVATION_EXTRACTION_REPORT",
            "claim_classification": "activation_extraction_metadata_report_not_benchmark_claim",
            "source_contract_id": "signature_fidelity_activation_extractor_contract_test",
            "source_contract_schema_version": "sno.signature_fidelity_activation_extractor_contract.v0",
            "source_contract_claim_classification": "activation_extractor_contract_not_benchmark_claim",
            "source_activation_dataset_manifest_id": "signature_fidelity_activation_dataset_manifest_test",
            "payload_boundary": {
                "explicit_payload_command_used": True,
                "input_paths_rendered": False,
                "raw_tensor_values_rendered": False,
                "behavior_tokens_rendered": False,
                "metric_distance_matrices_rendered": False,
                "raw_feature_vectors_rendered": False,
            },
            "payload_artifact_hashes": {
                "state_tensor_payload_sha256": "a" * 64,
                "behavior_payload_sha256": "b" * 64,
                "metric_bundle_payload_sha256": "c" * 64,
            },
            "feature_families": [
                "activation_norm_summary",
                "activation_centering_summary",
                "pairwise_distance_summary",
                "neighborhood_preservation_summary",
                "declared_edge_distance_summary",
                "behavior_hit_rate_summary",
                "metric_bundle_gate_summary",
            ],
            "summary_row_count": 1,
            "summary_rows": [
                {
                    "row_id": "activation_summary_test",
                    "layer_index": 12,
                    "unit_scope": "distance_unit_state_summary",
                    "unit_count": 7,
                    "coordinate_dimension": 768,
                }
            ],
            "limitations": ["metadata-safe activation extraction report; not benchmark evidence"],
        },
    )
    return path


def sample_cyclic_sno_adapter_package(scan_root: Path) -> Path:
    package_dir = scan_root / "cyclic_sno_adapter_package"
    build_adapter_package(
        metric_bundle=json.loads((FIXTURE_DIR / "cyclic_bridge_source_v0.json").read_text()),
        metric_bundle_manifest=json.loads((FIXTURE_DIR / "cyclic_metric_bundle_manifest_v0.json").read_text()),
        prompt_set_ids=["weekdays_v0"],
        metrics=["cosine_distance"],
        output_dir=package_dir,
    )
    return package_dir / "adapter_index.json"


def sample_activation_observer_gate(scan_root: Path) -> Path:
    path = scan_root / "activation_observer_gate.json"
    report = gate_report()
    write_json(path, report)
    return path


def sample_activation_observer_family_scale_up(scan_root: Path) -> Path:
    path = scan_root / "activation_observer_family_scale_up.json"
    report = family_report()
    write_json(path, report)
    return path


def test_build_lab_index_is_metadata_only_and_records_failures(tmp_path: Path) -> None:
    repo_root = Path.cwd()
    scan_root = tmp_path / "scan"
    artifact_path = scan_root / "metrics" / "metric_bundle.json"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_text("{}\n")
    sample_payload_summary(scan_root, artifact_path)
    sample_gate_report(scan_root)
    sample_family_diagnostic(scan_root)
    sample_behavior_diagnostic(scan_root)
    sample_structure_recovery_report(scan_root)
    sample_smoke_suite_summary(scan_root)
    sample_mfkan_replay_sensitivity_package(scan_root)
    sample_activation_extraction_report(scan_root)
    sample_cyclic_sno_adapter_package(scan_root)
    sample_activation_observer_gate(scan_root)
    sample_activation_observer_family_scale_up(scan_root)
    raw_row_path = scan_root / "behavior" / "raw_row.json"
    write_json(
        raw_row_path,
        {
            "schema_version": "sno.cyclic_benchmark_behavior_row.v0",
            "prompt_text": "SECRET PROMPT SHOULD NOT BE INDEXED",
            "top_tokens": [{"token_text": "SECRET TOKEN"}],
        },
    )
    hf_cache = tmp_path / "hf"
    model_cache_snapshot_path(
        hf_cache, "EleutherAI/pythia-410m-deduped", "c4fc8d586d62df497f1f9b69d66d3ca419992d3e"
    ).mkdir(parents=True)

    index = build_lab_index(
        repo_root=repo_root,
        scan_roots=[scan_root],
        lab_root=tmp_path / "lab",
        hf_hub_cache=hf_cache,
        wandb_dir=tmp_path / "wandb",
        run_root=tmp_path / "runs",
    )
    serialized = json.dumps(index, sort_keys=True)

    assert index["claim_classification"] == "metadata_index_not_benchmark_claim"
    assert index["raw_payload_content_indexed"] is False
    assert index["summary"]["payload_run_count"] == 1
    assert index["summary"]["structure_recovery_report_count"] == 1
    assert index["summary"]["smoke_suite_summary_count"] == 1
    assert index["summary"]["mfkan_replay_sensitivity_package_count"] == 1
    assert index["summary"]["activation_extraction_report_count"] == 1
    assert index["summary"]["cyclic_sno_adapter_package_count"] == 1
    assert index["summary"]["activation_observer_gate_count"] == 1
    assert index["summary"]["activation_observer_family_scale_up_count"] == 1
    assert index["summary"]["blocked_activation_observer_family_model_count"] == 2
    assert index["summary"]["failed_gate_report_count"] == 1
    assert index["gate_reports"][0]["failing_gate_ids"] == ["G5_TOPOLOGY_VALIDITY"]
    assert index["structure_recovery_reports"][0]["model_key"] == "pythia1b"
    assert index["smoke_suite_summaries"][0]["model_keys"] == ["pythia1b"]
    assert index["mfkan_replay_sensitivity_packages"][0]["validation_valid"] is True
    assert index["activation_extraction_reports"][0]["summary_row_count"] == 1
    assert index["activation_extraction_reports"][0]["artifact_hashes_present"]["state_tensor_payload_sha256"] is True
    adapter_package = index["cyclic_sno_adapter_packages"][0]
    assert adapter_package["validated"] is True
    assert adapter_package["adapter_count"] == 1
    assert adapter_package["prompt_set_ids"] == ["weekdays_v0"]
    assert adapter_package["metrics"] == ["cosine_distance"]
    assert adapter_package["metric_bundle_manifest_id"] == "metric_bundle_manifest_fixture_v0"
    assert index["activation_observer_gates"][0]["validated"] is True
    assert index["activation_observer_family_scale_ups"][0]["validated"] is True
    assert "blocked_cache_snapshot_missing" in json.dumps(index["activation_observer_family_scale_ups"], sort_keys=True)
    assert any(model["model_key"] == "pythia410m" and model["hf_snapshot_exists"] for model in index["models"])
    assert "SECRET PROMPT SHOULD NOT BE INDEXED" not in serialized
    assert "SECRET TOKEN" not in serialized
    assert "canonical_metrics" not in serialized
    assert index["ignored_json_files"] == [{"path": str(raw_row_path.resolve()), "reason": "raw_payload_schema_not_indexed"}]


def test_model_card_does_not_attach_unbound_failed_gates(tmp_path: Path) -> None:
    repo_root = Path.cwd()
    scan_root = tmp_path / "scan"
    artifact_path = scan_root / "metrics" / "metric_bundle.json"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_text("{}\n")
    sample_payload_summary(scan_root, artifact_path)
    sample_gate_report(scan_root)
    sample_family_diagnostic(scan_root)
    sample_behavior_diagnostic(scan_root)
    sample_mfkan_replay_sensitivity_package(scan_root)
    sample_activation_extraction_report(scan_root)
    sample_structure_recovery_report(scan_root)
    sample_smoke_suite_summary(scan_root)
    sample_cyclic_sno_adapter_package(scan_root)
    sample_activation_observer_gate(scan_root)
    sample_activation_observer_family_scale_up(scan_root)

    index = build_lab_index(repo_root=repo_root, scan_roots=[scan_root], lab_root=tmp_path / "lab")
    card = model_card_from_index(index, model_key="pythia1b")
    markdown = model_card_markdown(card)

    assert card["claim_classification"] == "structural_model_card_not_benchmark_claim"
    assert card["readiness_label"] == "metadata_ready_needs_human_review"
    assert card["gate_report_count"] == 0
    assert card["unbound_gate_report_count"] == 1
    assert "G5_TOPOLOGY_VALIDITY" not in markdown
    assert "letters_multitemplate_v0" in markdown
    assert "letters_multitemplate_pythia1b_v0_local" in markdown
    assert card["cyclic_sno_adapter_package_count"] == 1
    assert card["activation_observer_gate_count"] == 1
    assert card["activation_observer_family_row_count"] == 1
    assert "Cyclic SNO adapter packages" in markdown
    assert "Activation observer gates" in markdown
    assert "Activation observer family readiness" in markdown
    assert "blocked_cache_snapshot_missing" in markdown
    assert "metric_bundle_manifest_fixture_v0" in markdown
    assert "weekdays_v0" in markdown
    assert "canonical_metrics" not in markdown
    assert "top_tokens" not in markdown


def test_v0_gate_report_model_ref_cannot_create_model_binding(tmp_path: Path) -> None:
    scan_root = tmp_path / "scan"
    gate_path = sample_gate_report(scan_root)
    gate_payload = json.loads(gate_path.read_text())
    gate_payload["model_ref"] = {
        "model_key": "pythia410m",
        "model_revision": "c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
    }
    write_json(gate_path, gate_payload)

    index = build_lab_index(
        repo_root=Path.cwd(),
        scan_roots=[scan_root],
        lab_root=tmp_path / "lab",
    )
    indexed_gate = index["gate_reports"][0]

    assert indexed_gate["model_key"] is None
    assert indexed_gate["model_binding_status"] == "unbound"
    assert model_card_from_index(index, model_key="pythia410m")["gate_report_count"] == 0


def test_dashboard_renders_metadata_only_observer_summary(tmp_path: Path) -> None:
    repo_root = Path.cwd()
    scan_root = tmp_path / "scan"
    artifact_path = scan_root / "metrics" / "metric_bundle.json"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_text("{}\n")
    sample_payload_summary(scan_root, artifact_path)
    sample_gate_report(scan_root)
    sample_family_diagnostic(scan_root)
    sample_behavior_diagnostic(scan_root)
    sample_mfkan_replay_sensitivity_package(scan_root)
    sample_activation_extraction_report(scan_root)
    sample_cyclic_sno_adapter_package(scan_root)
    sample_activation_observer_gate(scan_root)
    sample_activation_observer_family_scale_up(scan_root)
    write_json(
        scan_root / "behavior" / "raw_row.json",
        {
            "schema_version": "sno.cyclic_benchmark_behavior_row.v0",
            "prompt_text": "SECRET PROMPT SHOULD NOT BE INDEXED",
            "top_tokens": [{"token_text": "SECRET TOKEN"}],
        },
    )

    index = build_lab_index(repo_root=repo_root, scan_roots=[scan_root], lab_root=tmp_path / "lab")
    html = dashboard_html(index)

    assert "metadata_dashboard_not_benchmark_claim" in html
    assert "claim_blocked" in html
    assert "G5_TOPOLOGY_VALIDITY" in html
    assert "months_v0" in html
    assert "MFKAN replay sensitivity packages" in html
    assert "Activation extraction reports" in html
    assert "Cyclic SNO adapter packages" in html
    assert "Activation observer gates" in html
    assert "Activation observer family readiness" in html
    assert "Experiment operations view" in html
    assert "Gate health" in html
    assert "Run coverage" in html
    assert "Structure signal" in html
    assert "Scale-up blockers" in html
    assert "real_metadata_mfkan_replay_sensitivity_package_not_benchmark_claim" in html
    assert "activation_extraction_metadata_report_not_benchmark_claim" in html
    assert "signature_fidelity_activation_extraction_report_test" in html
    assert "metric_bundle_manifest_fixture_v0" in html
    assert "weekdays_v0" in html
    assert "cosine_distance" in html
    assert "blocked_cache_snapshot_missing" in html
    assert "blocked_model_not_runner_ready" in html
    assert "canonical_metrics" not in html
    assert "SECRET PROMPT SHOULD NOT BE INDEXED" not in html
    assert "SECRET TOKEN" not in html
    report = validate_dashboard_content(html, index=index)
    assert report["valid"] is True


def test_dashboard_validator_rejects_raw_payload_and_claim_upgrade_text(tmp_path: Path) -> None:
    repo_root = Path.cwd()
    scan_root = tmp_path / "scan"
    artifact_path = scan_root / "metrics" / "metric_bundle.json"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_text("{}\n")
    sample_payload_summary(scan_root, artifact_path)
    sample_gate_report(scan_root)
    index = build_lab_index(repo_root=repo_root, scan_roots=[scan_root], lab_root=tmp_path / "lab")
    unsafe_html = dashboard_html(index).replace(
        "</main>",
        "<section>prompt_text top_tokens final_token_layers.safetensors validated SNO production ready</section></main>",
    )
    report = validate_dashboard_content(unsafe_html, index=index)

    assert report["valid"] is False
    assert "prohibited_raw_or_claim_text_present" in report["errors"]
    assert "prompt_text" in report["prohibited_substrings_present"]
    assert ".safetensors" in report["prohibited_substrings_present"]


def test_stage1_no_artifact_scan_indexes_only_explicit_disposition_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_candidate_scan(_roots: list[Path]) -> list[Path]:
        raise AssertionError("artifact JSON traversal must stay disabled")

    def fail_wandb_scan(_path: Path) -> list[dict[str, object]]:
        raise AssertionError("W&B enumeration must stay disabled")

    monkeypatch.setattr("neural_geometry.lab_index.candidate_json_paths", fail_candidate_scan)
    monkeypatch.setattr("neural_geometry.lab_index.index_wandb_offline_runs", fail_wandb_scan)

    index = build_lab_index(
        repo_root=Path.cwd(),
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
    )

    assert index["artifact_scan_enabled"] is False
    assert index["scan_roots"] == []
    assert index["payload_runs"] == []
    assert index["gate_reports"] == []
    assert index["wandb_offline_runs"] == []
    assert index["summary"]["retrospective_quarantined_payload_count"] == 8
    assert index["summary"]["retrospective_manifest_collision_payload_count"] == 7
    assert index["summary"]["retrospective_aggregate_exclusion_count"] == 8
    assert index["summary"]["retrospective_historical_failed_gate_report_count"] == 1

    pythia6_9b = model_card_from_index(index, model_key="pythia6_9b")
    pythia70m = model_card_from_index(index, model_key="pythia70m")
    assert pythia6_9b["readiness_label"] == "claim_blocked"
    assert pythia6_9b["failed_gate_ids"] == ["G3_CONTROL_EXPECTATIONS", "G5_TOPOLOGY_VALIDITY"]
    assert pythia70m["readiness_label"] == "claim_blocked"
    assert pythia70m["failed_gate_ids"] == []

    html = dashboard_html(index)
    assert "Stage 1 retrospective dispositions" in html
    assert "pythia6_9b" in html
    assert "pythia70m" in html
    assert "G3_CONTROL_EXPECTATIONS" in html
    assert "G5_TOPOLOGY_VALIDITY" in html
    assert validate_dashboard_content(html, index=index)["valid"] is True


def test_stage1_no_artifact_scan_rejects_scan_roots_and_missing_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        build_lab_index(
            repo_root=Path.cwd(),
            scan_roots=[tmp_path / "scan"],
            family_disposition_matrix_path=FAMILY_MATRIX_PATH,
            artifact_scan_enabled=False,
        )
    with pytest.raises(ValueError, match="requires --family-disposition-matrix"):
        build_lab_index(repo_root=Path.cwd(), artifact_scan_enabled=False)
    monkeypatch.setattr(
        "neural_geometry.lab_index.candidate_json_paths",
        lambda _roots: pytest.fail("artifact traversal must not begin before matrix-mode rejection"),
    )
    with pytest.raises(ValueError, match="requires --no-artifact-scan"):
        build_lab_index(
            repo_root=Path.cwd(),
            family_disposition_matrix_path=FAMILY_MATRIX_PATH,
            artifact_scan_enabled=True,
        )


def test_stage1_no_artifact_scan_requires_frozen_matrix_digest(tmp_path: Path) -> None:
    tampered = json.loads(FAMILY_MATRIX_PATH.read_text())
    tampered["source"]["audit_sha256"] = "0" * 64
    fake_repo = tmp_path / "fake_repo"
    tampered_path = (
        fake_repo / "protocols/governance/pythia_cyclic_family_disposition_matrix_v1.json"
    )
    write_json(tampered_path, tampered)

    with pytest.raises(ValueError, match="frozen Stage 1 canonical digest"):
        build_lab_index(
            repo_root=fake_repo,
            family_disposition_matrix_path=tampered_path,
            artifact_scan_enabled=False,
        )


def test_stage1_no_artifact_scan_rejects_noncanonical_matrix_copy(tmp_path: Path) -> None:
    copied_matrix = tmp_path / "copied_family_matrix.json"
    copied_matrix.write_text(FAMILY_MATRIX_PATH.read_text())

    with pytest.raises(ValueError, match="canonical repository governance artifact"):
        build_lab_index(
            repo_root=Path.cwd(),
            family_disposition_matrix_path=copied_matrix,
            artifact_scan_enabled=False,
        )


def test_stage1_no_artifact_scan_does_not_probe_hf_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hf_cache = tmp_path / "hf-cache-must-not-be-probed"
    original_exists = Path.exists

    def guarded_exists(path: Path) -> bool:
        if str(path).startswith(str(hf_cache)):
            raise AssertionError("Stage 1 no-scan mode must not stat Hugging Face snapshots")
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", guarded_exists)
    index = build_lab_index(
        repo_root=Path.cwd(),
        lab_root=tmp_path / "lab",
        hf_hub_cache=hf_cache,
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
    )

    assert all(model["hf_snapshot_checked"] is False for model in index["models"])
    assert all(model["hf_snapshot_exists"] is None for model in index["models"])


def test_stage1_matrix_revisions_must_match_model_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_index_models = lab_index_module.index_models

    def drifted_index_models(*args, **kwargs):  # type: ignore[no-untyped-def]
        models = original_index_models(*args, **kwargs)
        next(model for model in models if model["model_key"] == "pythia6_9b")["revision"] = "f" * 40
        return models

    monkeypatch.setattr(lab_index_module, "index_models", drifted_index_models)

    with pytest.raises(ValueError, match="revision does not match the model registry: pythia6_9b"):
        build_lab_index(
            repo_root=Path.cwd(),
            lab_root=tmp_path / "lab",
            family_disposition_matrix_path=FAMILY_MATRIX_PATH,
            artifact_scan_enabled=False,
        )


def test_stage1_report_package_preserves_model_bound_dispositions(tmp_path: Path) -> None:
    output_dir = tmp_path / "stage1_report_package"

    manifest = build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )

    assert manifest["artifact_scan_enabled"] is False
    assert manifest["dashboard_valid"] is True
    assert len(manifest["model_cards"]) == 8
    pythia6_9b = (output_dir / "model_cards/pythia6_9b_model_card.md").read_text()
    pythia70m = (output_dir / "model_cards/pythia70m_model_card.md").read_text()
    assert "G3_CONTROL_EXPECTATIONS" in pythia6_9b
    assert "G5_TOPOLOGY_VALIDITY" in pythia6_9b
    assert "G3_CONTROL_EXPECTATIONS" not in pythia70m
    assert "G5_TOPOLOGY_VALIDITY" not in pythia70m
    assert "quarantined_exploratory_only" in pythia70m
    validation = validate_lab_report_package(output_dir)
    assert manifest["schema_version"] == "sno.local_lab_report_package.v1"
    assert json.loads((output_dir / "lab_index.json").read_text())["schema_version"] == "sno.local_lab_index.v1"
    assert validation["schema_version"] == "sno.local_lab_report_package_validation.v1"
    assert validation["valid"] is True


def test_stage1_report_package_rejects_incomplete_matrix_model_coverage(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one card for every matrix model"):
        build_lab_report_package(
            repo_root=Path.cwd(),
            output_dir=tmp_path / "incomplete_stage1_package",
            lab_root=tmp_path / "lab",
            family_disposition_matrix_path=FAMILY_MATRIX_PATH,
            artifact_scan_enabled=False,
            model_keys=["pythia70m"],
        )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda content: content + "\nG3_CONTROL_EXPECTATIONS G5_TOPOLOGY_VALIDITY\n",
        lambda content: content.replace(
            "status=`quarantined_exploratory_only`",
            "status=`admitted_for_retrospective_gating`",
            1,
        ),
    ],
)
def test_stage1_report_package_rejects_model_card_binding_tampering(
    tmp_path: Path,
    mutation,  # type: ignore[no-untyped-def]
) -> None:
    output_dir = tmp_path / "tampered_stage1_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    card_path = output_dir / "model_cards/pythia70m_model_card.md"
    card_path.write_text(mutation(card_path.read_text()))

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "model_card_validation_failed" in validation["errors"]
    assert "model_card_content_mismatch" in validation["model_card_reports"][0]["errors"]


def test_stage1_report_package_rejects_dashboard_binding_tampering(tmp_path: Path) -> None:
    output_dir = tmp_path / "tampered_stage1_dashboard_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    dashboard_path = output_dir / "dashboard.html"
    dashboard_path.write_text(
        dashboard_path.read_text().replace(
            "pythia70m",
            "pythia70m G3_CONTROL_EXPECTATIONS G5_TOPOLOGY_VALIDITY",
            1,
        )
    )

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "dashboard_content_mismatch" in validation["errors"]


def test_stage1_report_package_validator_rejects_incomplete_manifest_cards(tmp_path: Path) -> None:
    output_dir = tmp_path / "tampered_stage1_manifest_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    manifest_path = output_dir / "report_package_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model_cards"] = manifest["model_cards"][:1]
    write_json(manifest_path, manifest)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "retrospective_model_card_coverage_mismatch" in validation["errors"]


def test_stage1_report_package_rejects_self_consistent_poisoned_index(tmp_path: Path) -> None:
    output_dir = tmp_path / "poisoned_stage1_index_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    index_path = output_dir / "lab_index.json"
    index = json.loads(index_path.read_text())
    matrix = index["retrospective_family_disposition_matrices"][0]
    pythia70m = next(row for row in matrix["rows"] if row["model_key"] == "pythia70m")
    pythia70m["gate_report"]["failed_gate_ids"] = [
        "G3_CONTROL_EXPECTATIONS",
        "G5_TOPOLOGY_VALIDITY",
    ]
    write_json(index_path, index)
    dashboard_path = output_dir / "dashboard.html"
    dashboard_path.write_text(dashboard_html(index))
    write_json(
        output_dir / "dashboard_validation.json",
        validate_dashboard_file(dashboard_path, index_path=index_path),
    )
    manifest_path = output_dir / "report_package_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for card_entry in manifest["model_cards"]:
        card = model_card_from_index(index, model_key=card_entry["model_key"])
        card_path = Path(card_entry["path"])
        card_path.write_text(model_card_markdown(card))
        card_entry["claim_classification"] = card["claim_classification"]
        card_entry["readiness_label"] = card["readiness_label"]
        card_entry["failed_gate_ids"] = card["failed_gate_ids"]
    write_json(manifest_path, manifest)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "indexed_retrospective_matrix_source_mismatch" in validation["errors"]


def test_stage1_report_package_rejects_invalid_timestamps_even_when_self_consistent(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "invalid_timestamp_stage1_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    invalid_timestamp = "private payload generated sometime"
    index_path = output_dir / "lab_index.json"
    index = json.loads(index_path.read_text())
    index["created_at"] = invalid_timestamp
    write_json(index_path, index)
    dashboard_path = output_dir / "dashboard.html"
    dashboard_path.write_text(dashboard_html(index))
    write_json(
        output_dir / "dashboard_validation.json",
        validate_dashboard_file(dashboard_path, index_path=index_path),
    )
    manifest_path = output_dir / "report_package_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["created_at"] = invalid_timestamp
    write_json(manifest_path, manifest)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "invalid_lab_index_created_at" in validation["errors"]
    assert "invalid_report_package_created_at" in validation["errors"]


def test_stage1_report_package_rejects_self_consistent_retrospective_downgrade(tmp_path: Path) -> None:
    output_dir = tmp_path / "downgraded_stage1_index_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    index_path = output_dir / "lab_index.json"
    index = json.loads(index_path.read_text())
    index["retrospective_family_disposition_matrices"] = []
    for key in (
        "retrospective_family_disposition_matrix_count",
        "retrospective_quarantined_payload_count",
        "retrospective_manifest_collision_payload_count",
        "retrospective_aggregate_exclusion_count",
        "retrospective_historical_failed_gate_report_count",
    ):
        index["summary"][key] = 0
    write_json(index_path, index)
    dashboard_path = output_dir / "dashboard.html"
    dashboard_path.write_text(dashboard_html(index))
    write_json(
        output_dir / "dashboard_validation.json",
        validate_dashboard_file(dashboard_path, index_path=index_path),
    )
    manifest_path = output_dir / "report_package_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["summary"] = index["summary"]
    for card_entry in manifest["model_cards"]:
        card = model_card_from_index(index, model_key=card_entry["model_key"])
        Path(card_entry["path"]).write_text(model_card_markdown(card))
        card_entry["claim_classification"] = card["claim_classification"]
        card_entry["readiness_label"] = card["readiness_label"]
        card_entry["failed_gate_ids"] = card["failed_gate_ids"]
    write_json(manifest_path, manifest)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "retrospective_package_requires_exactly_one_matrix" in validation["errors"]


def test_stage1_report_package_rejects_manifest_value_bypasses(tmp_path: Path) -> None:
    output_dir = tmp_path / "manifest_value_bypass_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    manifest_path = output_dir / "report_package_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model_cards"].append("RAW SECRET CONTENT")
    manifest["limitations"] = ["validated SNO and production ready", "private prompt: swordfish"]
    write_json(manifest_path, manifest)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "invalid_model_cards_manifest" in validation["errors"]
    assert "invalid_report_package_limitations" in validation["errors"]


@pytest.mark.parametrize(
    ("field", "expected_error"),
    [
        ("output_dir", "invalid_report_package_output_dir"),
        ("manifest", "invalid_report_package_manifest_path"),
        ("index", "invalid_index_path"),
        ("dashboard", "invalid_dashboard_path"),
        ("dashboard_validation", "invalid_dashboard_validation_path"),
    ],
)
def test_stage1_report_package_rejects_null_declared_paths(
    tmp_path: Path,
    field: str,
    expected_error: str,
) -> None:
    output_dir = tmp_path / f"null_{field}_stage1_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    manifest_path = output_dir / "report_package_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest[field] = None
    write_json(manifest_path, manifest)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert expected_error in validation["errors"]


def test_stage1_report_package_rejects_null_model_card_path(tmp_path: Path) -> None:
    output_dir = tmp_path / "null_card_path_stage1_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    manifest_path = output_dir / "report_package_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model_cards"][0]["path"] = None
    write_json(manifest_path, manifest)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "invalid_model_card_path" in validation["errors"]


def test_stage1_report_package_does_not_dereference_invalid_declared_index_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "external_index_path_stage1_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    external_index = tmp_path / "must_not_be_read.json"
    external_index.write_text('{"prompt_text":"SECRET"}\n')
    manifest_path = output_dir / "report_package_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["index"] = str(external_index)
    write_json(manifest_path, manifest)
    original_read_json = lab_index_module.read_json

    def guarded_read_json(path: Path):  # type: ignore[no-untyped-def]
        if path.resolve() == external_index.resolve():
            raise AssertionError("validator dereferenced an invalid declared path")
        return original_read_json(path)

    monkeypatch.setattr(lab_index_module, "read_json", guarded_read_json)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "invalid_index_path" in validation["errors"]


def test_stage1_report_package_does_not_dereference_invalid_matrix_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "external_matrix_path_stage1_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    external_matrix = tmp_path / "must_not_be_read_matrix.json"
    external_matrix.write_text(FAMILY_MATRIX_PATH.read_text())
    index_path = output_dir / "lab_index.json"
    index = json.loads(index_path.read_text())
    index["retrospective_family_disposition_matrices"][0]["path"] = str(external_matrix)
    write_json(index_path, index)
    original_read_json = lab_index_module.read_json

    def guarded_read_json(path: Path):  # type: ignore[no-untyped-def]
        if path.resolve() == external_matrix.resolve():
            raise AssertionError("validator dereferenced an invalid matrix source")
        return original_read_json(path)

    monkeypatch.setattr(lab_index_module, "read_json", guarded_read_json)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "invalid_retrospective_matrix_source_path" in validation["errors"]


def test_stage1_report_package_rejects_symlink_before_reading_content(tmp_path: Path) -> None:
    output_dir = tmp_path / "symlinked_stage1_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    external_card = tmp_path / "external_card.md"
    external_card.write_text("prompt_text SECRET\n")
    card_path = output_dir / "model_cards/pythia70m_model_card.md"
    card_path.unlink()
    card_path.symlink_to(external_card)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert validation["errors"] == ["unsafe_report_package_symlink"]


@pytest.mark.parametrize(
    ("target", "expected_error"),
    [
        ("index", "prohibited_metadata_keys_in_index"),
        ("manifest", "prohibited_metadata_keys_in_manifest"),
        ("dashboard_validation", "prohibited_metadata_keys_in_dashboard_validation"),
    ],
)
def test_stage1_report_package_rejects_raw_keys_in_packaged_json(
    tmp_path: Path,
    target: str,
    expected_error: str,
) -> None:
    output_dir = tmp_path / f"raw_key_{target}_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    target_path = {
        "index": output_dir / "lab_index.json",
        "manifest": output_dir / "report_package_manifest.json",
        "dashboard_validation": output_dir / "dashboard_validation.json",
    }[target]
    payload = json.loads(target_path.read_text())
    payload["prompt_text" if target != "dashboard_validation" else "top_tokens"] = "SECRET RAW DATA"
    if target == "index":
        payload["raw_payload_content_indexed"] = True
    write_json(target_path, payload)

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert expected_error in validation["errors"]


def test_stage1_report_package_rejects_extra_files_and_nonempty_output(tmp_path: Path) -> None:
    output_dir = tmp_path / "stage1_extra_file_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        lab_root=tmp_path / "lab",
        family_disposition_matrix_path=FAMILY_MATRIX_PATH,
        artifact_scan_enabled=False,
        model_keys=STAGE1_MODEL_KEYS,
    )
    (output_dir / "secret_raw_payload.jsonl").write_text(
        '{"prompt_text":"SECRET","top_tokens":[]}\n'
    )

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "report_package_file_set_mismatch" in validation["errors"]
    with pytest.raises(ValueError, match="absent or empty"):
        build_lab_report_package(
            repo_root=Path.cwd(),
            output_dir=output_dir,
            lab_root=tmp_path / "lab",
            family_disposition_matrix_path=FAMILY_MATRIX_PATH,
            artifact_scan_enabled=False,
            model_keys=STAGE1_MODEL_KEYS,
        )


def test_lab_index_and_model_card_clis_write_outputs(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    scan_root = tmp_path / "scan"
    artifact_path = scan_root / "metrics" / "metric_bundle.json"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_text("{}\n")
    sample_payload_summary(scan_root, artifact_path)
    sample_gate_report(scan_root)
    index_output = tmp_path / "out" / "lab_index.json"
    card_output = tmp_path / "out" / "pythia410m_model_card.md"
    dashboard_output = tmp_path / "out" / "dashboard.html"

    main(["--repo-root", str(Path.cwd()), "--scan-root", str(scan_root), "--lab-root", str(tmp_path / "lab"), "--output", str(index_output)])
    model_card_main(["--index", str(index_output), "--model-key", "pythia410m", "--output", str(card_output)])
    dashboard_main(["--index", str(index_output), "--output", str(dashboard_output)])
    validate_dashboard_main(["--dashboard", str(dashboard_output), "--index", str(index_output)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert json.loads(index_output.read_text())["summary"]["payload_run_count"] == 1
    assert card_output.read_text().startswith("# Structural Model Card: pythia410m")
    assert "Neural Geometry Local Lab Dashboard" in dashboard_output.read_text()


def test_report_package_writes_metadata_only_bundle(tmp_path: Path) -> None:
    scan_root = tmp_path / "scan"
    artifact_path = scan_root / "metrics" / "metric_bundle.json"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_text("{}\n")
    sample_payload_summary(scan_root, artifact_path)
    sample_gate_report(scan_root)
    sample_family_diagnostic(scan_root)
    sample_behavior_diagnostic(scan_root)
    sample_cyclic_sno_adapter_package(scan_root)
    sample_activation_observer_gate(scan_root)
    sample_activation_observer_family_scale_up(scan_root)
    raw_row_path = scan_root / "behavior" / "raw_row.json"
    write_json(
        raw_row_path,
        {
            "schema_version": "sno.cyclic_benchmark_behavior_row.v0",
            "prompt_text": "SECRET PROMPT SHOULD NOT BE PACKAGED",
            "top_tokens": [{"token_text": "SECRET TOKEN"}],
        },
    )
    output_dir = tmp_path / "report_package"

    manifest = build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        scan_roots=[scan_root],
        lab_root=tmp_path / "lab",
        model_keys=["pythia410m"],
    )
    serialized_manifest = json.dumps(manifest, sort_keys=True)
    dashboard = (output_dir / "dashboard.html").read_text()
    model_card = (output_dir / "model_cards" / "pythia410m_model_card.md").read_text()

    assert manifest["claim_classification"] == "metadata_report_package_not_benchmark_claim"
    assert manifest["raw_payload_content_packaged"] is False
    assert manifest["dashboard_valid"] is True
    assert len(manifest["model_cards"]) == 1
    assert manifest["summary"]["cyclic_sno_adapter_package_count"] == 1
    assert manifest["summary"]["activation_observer_gate_count"] == 1
    assert manifest["summary"]["activation_observer_family_scale_up_count"] == 1
    assert (output_dir / "lab_index.json").exists()
    assert (output_dir / "dashboard_validation.json").exists()
    assert "G5_TOPOLOGY_VALIDITY" in dashboard
    assert "G5_TOPOLOGY_VALIDITY" not in model_card
    assert "Cyclic SNO adapter packages" in dashboard
    assert "Cyclic SNO adapter packages" in model_card
    assert "Activation observer gates" in dashboard
    assert "Activation observer family readiness" in dashboard
    assert "Activation observer gates" in model_card
    assert "Activation observer family readiness" in model_card
    assert "metric_bundle_manifest_fixture_v0" in dashboard
    assert "metric_bundle_manifest_fixture_v0" in model_card
    assert "canonical_metrics" not in dashboard
    assert "canonical_metrics" not in model_card
    assert "SECRET PROMPT SHOULD NOT BE PACKAGED" not in serialized_manifest
    assert "SECRET PROMPT SHOULD NOT BE PACKAGED" not in dashboard
    assert "SECRET PROMPT SHOULD NOT BE PACKAGED" not in model_card
    validation = validate_lab_report_package(output_dir)
    assert validation["valid"] is True
    assert validation["errors"] == []


def test_report_package_validator_rejects_unsafe_model_card(tmp_path: Path) -> None:
    scan_root = tmp_path / "scan"
    artifact_path = scan_root / "metrics" / "metric_bundle.json"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_text("{}\n")
    sample_payload_summary(scan_root, artifact_path)
    sample_gate_report(scan_root)
    output_dir = tmp_path / "report_package"
    build_lab_report_package(
        repo_root=Path.cwd(),
        output_dir=output_dir,
        scan_roots=[scan_root],
        lab_root=tmp_path / "lab",
        model_keys=["pythia410m"],
    )
    card_path = output_dir / "model_cards" / "pythia410m_model_card.md"
    card_path.write_text(card_path.read_text() + "\nprompt_text top_tokens production ready\n")

    validation = validate_lab_report_package(output_dir)

    assert validation["valid"] is False
    assert "model_card_validation_failed" in validation["errors"]
    assert validation["model_card_reports"][0]["valid"] is False


def test_report_package_cli_writes_manifest(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    scan_root = tmp_path / "scan"
    artifact_path = scan_root / "metrics" / "metric_bundle.json"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_text("{}\n")
    sample_payload_summary(scan_root, artifact_path)
    sample_gate_report(scan_root)
    output_dir = tmp_path / "report_package"

    report_package_main(
        [
            "--repo-root",
            str(Path.cwd()),
            "--scan-root",
            str(scan_root),
            "--lab-root",
            str(tmp_path / "lab"),
            "--model-key",
            "pythia410m",
            "--output-dir",
            str(output_dir),
        ]
    )
    validate_report_package_main(["--report-dir", str(output_dir)])

    output = capsys.readouterr().out
    manifest = json.loads((output_dir / "report_package_manifest.json").read_text())
    assert '"valid": true' in output
    assert manifest["dashboard_valid"] is True
    assert manifest["model_cards"][0]["model_key"] == "pythia410m"
