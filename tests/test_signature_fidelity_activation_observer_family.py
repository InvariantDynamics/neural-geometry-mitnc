from __future__ import annotations
# pyright: reportImplicitRelativeImport=false, reportMissingImports=false, reportMissingTypeArgument=false

import json
from pathlib import Path

import pytest

from neural_geometry.model_ladder import MODEL_LADDER_PLAN_CLAIM_CLASSIFICATION, MODEL_LADDER_PLAN_EVIDENCE_CLASS, MODEL_LADDER_PLAN_SCHEMA_VERSION
from neural_geometry.signature_fidelity_activation_observer_family import (
    ACTIVATION_OBSERVER_FAMILY_CLAIM_CLASSIFICATION,
    build_activation_observer_family_scale_up,
    main,
    package_main,
    validate_activation_observer_family_package,
    validate_activation_observer_family_scale_up,
    validate_main,
    validate_package_main,
    write_activation_observer_family_package,
)
from test_signature_fidelity_activation_observer_gate import gate_report


def ladder_plan() -> dict:
    return {
        "schema_version": MODEL_LADDER_PLAN_SCHEMA_VERSION,
        "evidence_class": MODEL_LADDER_PLAN_EVIDENCE_CLASS,
        "claim_classification": MODEL_LADDER_PLAN_CLAIM_CLASSIFICATION,
        "summary": {"readiness_counts": {"ready_for_local_payload": 1, "ready_after_cache_download": 1, "plan_only_runner_gap": 1}},
        "models": [
            {
                "model_key": "pythia410m",
                "model_id": "EleutherAI/pythia-410m-deduped",
                "revision": "c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
                "family": "pythia",
                "readiness": "ready_for_local_payload",
                "current_cyclic_runner_compatible": True,
                "default_layer_indices": [12, 24],
                "local_cache": {"snapshot_present": True, "snapshot_path": "/tmp/hf/pythia410m"},
            },
            {
                "model_key": "pythia1b",
                "model_id": "EleutherAI/pythia-1b-deduped",
                "revision": "7199d8fc61a6d565cd1f3c62bf11525b563e13b2",
                "family": "pythia",
                "readiness": "ready_after_cache_download",
                "current_cyclic_runner_compatible": True,
                "default_layer_indices": [8, 16],
                "local_cache": {"snapshot_present": False, "snapshot_path": "/tmp/hf/pythia1b"},
            },
            {
                "model_key": "llama4_scout",
                "model_id": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
                "revision": "gated-plan-only",
                "family": "llama",
                "readiness": "plan_only_runner_gap",
                "current_cyclic_runner_compatible": False,
                "default_layer_indices": [],
                "local_cache": {"snapshot_present": False, "snapshot_path": "/tmp/hf/llama4"},
            },
        ],
    }


def passing_gate_report() -> dict:
    report = gate_report()
    for row in report["gate_set"]["gates"]:
        if row["gate_id"] == "G1_contract_integrity":
            row["evidence"].update({"aligned_comparison_valid": True, "training_comparison_valid": True, "sensitivity_valid": True})
        elif row["gate_id"] == "G2_grouped_split_isolation":
            row["evidence"].update({"aligned_comparison_grouped_split_ready": True, "training_comparison_grouped_split_ready": True})
        elif row["gate_id"] == "G3_metadata_to_activation_baseline_improvement":
            row["evidence"].update({"a6_dry_run_contract_allowed": True, "training_gate_passed": True})
        elif row["gate_id"] == "G4_negative_control_degradation":
            row["evidence"].update({"metadata_controls_ready": True, "aligned_activation_controls_ready": True, "training_controls_ready": True})
        elif row["gate_id"] == "G5_calibration_abstention_sanity":
            row["evidence"].update({"neural_runner_brier_present": True, "abstention_coverage_present": True})
        elif row["gate_id"] == "G6_sensitivity_stability":
            row["evidence"].update({"sensitivity_passed": True, "condition_count": 1, "valid_condition_count": 1})
        elif row["gate_id"] == "G7_report_completeness_claim_boundary":
            row["evidence"].update(
                {
                    "source_reports_referenced": True,
                    "claim_boundary_present": True,
                    "raw_payload_content_rendered": False,
                    "gate_rows_complete": True,
                    "decision_boundary_safe": True,
                    "required_limitations_present": [True, True, True, True],
                }
            )
        row["passed"] = True
        row["status"] = "pass"
    report["gate_set"]["passed_gate_count"] = len(report["gate_set"]["gates"])
    report["gate_set"]["failed_gate_count"] = 0
    report["gate_set"]["overall_passed"] = True
    report["gate_set"]["overall_status"] = "pass_activation_observer_signal_gate"
    return report


def family_report() -> dict:
    return build_activation_observer_family_scale_up(
        model_ladder_plan=ladder_plan(),
        gate_reports_by_model={"pythia410m": passing_gate_report()},
    )


def test_activation_observer_family_scale_up_preserves_missing_gate_blockers() -> None:
    report = family_report()
    validation = validate_activation_observer_family_scale_up(report)
    rows = {row["model_key"]: row for row in report["model_rows"]}
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_activation_observer_family_scale_up.v0"
    assert report["claim_classification"] == ACTIVATION_OBSERVER_FAMILY_CLAIM_CLASSIFICATION
    assert rows["pythia410m"]["scale_up_status"] == "ready_for_family_scale_up_execution"
    assert rows["pythia1b"]["scale_up_status"] == "blocked_cache_snapshot_missing"
    assert rows["llama4_scout"]["scale_up_status"] == "blocked_model_not_runner_ready"
    assert report["scale_up_status_counts"]["ready_for_family_scale_up_execution"] == 1
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized


def test_activation_observer_family_scale_up_blocks_cache_missing_even_with_passing_gate() -> None:
    report = build_activation_observer_family_scale_up(
        model_ladder_plan=ladder_plan(),
        gate_reports_by_model={"pythia1b": passing_gate_report()},
        model_keys=["pythia1b"],
    )
    validation = validate_activation_observer_family_scale_up(report)
    row = report["model_rows"][0]

    assert row["scale_up_status"] == "blocked_cache_snapshot_missing"
    assert "cache_snapshot_missing" in row["blocking_reasons"]
    assert validation["valid"] is True


def test_activation_observer_family_scale_up_blocks_failed_gate() -> None:
    report = build_activation_observer_family_scale_up(
        model_ladder_plan=ladder_plan(),
        gate_reports_by_model={"pythia410m": gate_report()},
        model_keys=["pythia410m"],
    )
    validation = validate_activation_observer_family_scale_up(report)

    assert report["model_rows"][0]["scale_up_status"] in {
        "blocked_failed_activation_observer_gate",
        "ready_for_family_scale_up_execution",
    }
    if report["model_rows"][0]["activation_observer_gate"]["overall_passed"] is not True:
        assert report["model_rows"][0]["scale_up_status"] == "blocked_failed_activation_observer_gate"
    assert validation["valid"] is True


def test_activation_observer_family_validator_rejects_ready_model_without_gate() -> None:
    report = family_report()
    row = report["model_rows"][0]
    row["activation_observer_gate"]["overall_passed"] = False
    row["scale_up_status"] = "ready_for_family_scale_up_execution"

    validation = validate_activation_observer_family_scale_up(report)

    assert validation["valid"] is False
    assert "ready_model_without_passing_gate" in validation["errors"]


def test_activation_observer_family_validator_rejects_ready_model_without_cache_snapshot() -> None:
    report = build_activation_observer_family_scale_up(
        model_ladder_plan=ladder_plan(),
        gate_reports_by_model={"pythia1b": passing_gate_report()},
        model_keys=["pythia1b"],
    )
    row = report["model_rows"][0]
    row["scale_up_status"] = "ready_for_family_scale_up_execution"
    row["blocking_reasons"] = []

    validation = validate_activation_observer_family_scale_up(report)

    assert validation["valid"] is False
    assert "ready_model_without_cache_snapshot" in validation["errors"]


def test_activation_observer_family_validator_rejects_raw_payload_markers() -> None:
    report = family_report()
    report["activations"] = [[1.0, 2.0]]

    validation = validate_activation_observer_family_scale_up(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "activations" in validation["prohibited_key_paths"]


def test_activation_observer_family_package_contains_blockers(tmp_path: Path) -> None:
    paths = write_activation_observer_family_package(family_report(), tmp_path)
    validation = validate_activation_observer_family_package(tmp_path)
    summary = Path(paths["summary"]).read_text()
    manifest = json.loads(Path(paths["manifest"]).read_text())

    assert validation["valid"] is True
    assert "## Family Summary" in summary
    assert "blocked_cache_snapshot_missing" in summary
    assert manifest["raw_payload_content_packaged"] is False
    assert set(manifest["files"]) == {"activation_observer_family_scale_up", "validation", "summary"}


def test_activation_observer_family_package_validator_rejects_hash_drift(tmp_path: Path) -> None:
    write_activation_observer_family_package(family_report(), tmp_path)
    (tmp_path / "summary.md").write_text("# Signature/Fidelity Activation Observer Family Scale-Up Package\nmutated\n")

    validation = validate_activation_observer_family_package(tmp_path)

    assert validation["valid"] is False
    assert "invalid_manifest_sha256_summary" in validation["errors"]


def test_activation_observer_family_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ladder_path = tmp_path / "model_ladder.json"
    gate_path = tmp_path / "gate.json"
    output_path = tmp_path / "family.json"
    ladder_path.write_text(json.dumps(ladder_plan(), indent=2, sort_keys=True) + "\n")
    gate_path.write_text(json.dumps(passing_gate_report(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--model-ladder-plan",
        str(ladder_path),
        "--gate-report",
        f"pythia410m={gate_path}",
        "--output",
        str(output_path),
    ])
    validate_main(["--report", str(output_path)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert json.loads(output_path.read_text())["decision_boundary"]["status"] == "activation_observer_family_scale_up_metadata_only"


def test_activation_observer_family_package_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    family_path = tmp_path / "family.json"
    report_dir = tmp_path / "family_package"
    family_path.write_text(json.dumps(family_report(), indent=2, sort_keys=True) + "\n")

    package_main([
        "--repo-root",
        str(Path.cwd()),
        "--family-report",
        str(family_path),
        "--output-dir",
        str(report_dir),
    ])
    validate_package_main(["--report-dir", str(report_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (report_dir / "manifest.json").exists()
