from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import (
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.known_geometry_stage2g_v2_development_plan import (
    AUTHORIZATION_FLAG,
    build_stage2g_v2_development_plan,
    write_stage2g_v2_development_plan_package,
)
from neural_geometry.known_geometry_stage2g_v2_development_runner import (
    DEVELOPMENT_CLAIM_CLASSIFICATION,
    DEVELOPMENT_EVIDENCE_CLASS,
    MANIFEST_FILENAME,
    RUNNER_CONFIGURATION,
    RUNNER_IMPLEMENTATION_ID,
    Stage2GV2DevelopmentStageError,
    SUMMARY_FILENAME,
    SUMMARY_SCHEMA_VERSION,
    _operational_failure_summary,
    _summary_id,
    build_package_manifest,
    build_runner_preflight,
    execute_development,
    main,
    select_development_candidate,
    validate_development_package,
    validate_development_summary,
    validate_main,
    write_development_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
REDESIGN_PATH = REPO_ROOT / "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json"
GENERATOR_PATH = REPO_ROOT / "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json"
ANALYSIS_PATH = REPO_ROOT / "protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json"
FORMAL_PATH = REPO_ROOT / "protocols/metric_contracts/sno_formal_metrics_v1.json"


def _inputs() -> tuple[dict, dict, dict, dict, dict]:
    redesign = load_json_object(REDESIGN_PATH)
    generator = load_json_object(GENERATOR_PATH)
    analysis = load_json_object(ANALYSIS_PATH)
    formal = load_json_object(FORMAL_PATH)
    plan = build_stage2g_v2_development_plan(
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
    )
    return plan, redesign, generator, analysis, formal


def _failed_summary(plan: dict) -> dict:
    summary = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "development_execution_id": None,
        "evidence_class": DEVELOPMENT_EVIDENCE_CLASS,
        "claim_classification": DEVELOPMENT_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "development_plan_binding": {
            "development_plan_id": plan["development_plan_id"],
            "canonical_sha256": canonical_json_sha256(plan),
        },
        "runner_binding": {
            "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
            "runner_configuration_canonical_sha256": canonical_json_sha256(
                RUNNER_CONFIGURATION
            ),
        },
        "executed_input_role": "V2_REDESIGN_DEVELOPMENT",
        "development_execution_authorized": True,
        "required_authorization_flag": AUTHORIZATION_FLAG,
        "provisional_PS_v1_scale": 1.0,
        "provisional_LGD_v1_radius": 0.25,
        "provisional_parameters_portable": False,
        "reference_fit_support_digest": "a" * 64,
        "candidate_selection_support_digest": "b" * 64,
        "candidate_summaries": [
            {"topology_tolerance_multiplier": value, "gate_passed": False}
            for value in (0.0, 0.005, 0.01, 0.02, 0.03, 0.04)
        ],
        "selected_topology_tolerance_multiplier": None,
        "check_support_digest": None,
        "check_gate": None,
        "family_frame_cell_summaries": [],
        "outcome_status": "FAIL_NO_DEVELOPMENT_CANDIDATE",
        "executed_case_count": 2112,
        "check_support_read": False,
        "raw_payloads_persisted": False,
        "per_case_rows_persisted": False,
        "calibration_payloads_read": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "retry_under_same_contract_authorized": False,
        "next_step": "stop_and_preserve_failure",
    }
    summary["development_execution_id"] = _summary_id(summary)
    return summary


def test_runner_preflight_is_plan_bound_and_payload_free() -> None:
    plan, redesign, generator, analysis, formal = _inputs()
    preflight = build_runner_preflight(
        plan=plan,
        plan_dir=None,
        repo_root=REPO_ROOT,
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
        formal_metric_protocol=formal,
    )
    assert preflight["valid"] is True
    assert preflight["development_runner_ready"] is True
    assert preflight["development_execution_authorized"] is False
    assert preflight["reserved_support_generated"] is False
    assert preflight["check_support_read"] is False
    assert preflight["required_authorization_flag"] == AUTHORIZATION_FLAG


def test_execution_guard_fires_before_reserved_generator_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, redesign, generator, analysis, formal = _inputs()
    touched = False

    def forbidden(*args: object, **kwargs: object) -> None:
        nonlocal touched
        touched = True
        raise AssertionError("reserved generator must not be reached")

    monkeypatch.setattr(
        "neural_geometry.known_geometry_stage2g_v2_development_runner._generate_reserved_bundle",
        forbidden,
    )
    with pytest.raises(ValueError, match="explicit execution authorization"):
        execute_development(
            plan=plan,
            repo_root=REPO_ROOT,
            redesign_spec=redesign,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
            authorize_stage2g_v2_development_execution=False,
        )
    assert touched is False


def test_candidate_selection_uses_frozen_objective_and_lowest_tie_break() -> None:
    base = {
        "minimum_matched_PS_v1_margin": 0.2,
        "minimum_matched_PSE_v1_margin": 0.2,
        "minimum_matched_LGD_v1_margin": 0.2,
        "topology_class_accuracy_zero_missing": 1.0,
        "preserving_edge_fidelity_zero_missing": 1.0,
        "degree_rewire_edge_fidelity_zero_missing": 0.5,
        "observer_OOD_coverage": 0.75,
        "gate_passed": True,
    }
    rows = [
        {**base, "topology_tolerance_multiplier": value}
        for value in (0.02, 0.01)
    ]
    assert select_development_candidate(rows) == 0.01
    rows[0]["minimum_matched_PS_v1_margin"] = 0.3
    rows[0]["minimum_matched_PSE_v1_margin"] = 0.3
    rows[0]["minimum_matched_LGD_v1_margin"] = 0.3
    assert select_development_candidate(rows) == 0.02
    assert select_development_candidate([{**base, "gate_passed": False}]) is None


def test_preflight_rejects_plan_or_formal_protocol_tampering() -> None:
    plan, redesign, generator, analysis, formal = _inputs()
    tampered_plan = deepcopy(plan)
    tampered_plan["workload_contract"]["case_count"] = 1
    assert build_runner_preflight(
        plan=tampered_plan,
        plan_dir=None,
        repo_root=REPO_ROOT,
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
        formal_metric_protocol=formal,
    )["valid"] is False
    tampered_formal = deepcopy(formal)
    tampered_formal["protocol_id"] = "tampered"
    assert build_runner_preflight(
        plan=plan,
        plan_dir=None,
        repo_root=REPO_ROOT,
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
        formal_metric_protocol=tampered_formal,
    )["valid"] is False


def test_summary_validator_accepts_failure_and_rejects_raw_leaks() -> None:
    plan, *_ = _inputs()
    summary = _failed_summary(plan)
    assert validate_development_summary(summary, plan=plan)["valid"] is True
    leaked = deepcopy(summary)
    leaked["observer_frame"] = {"distance_channel": [[0.0]]}
    leaked["development_execution_id"] = _summary_id(leaked)
    validation = validate_development_summary(leaked, plan=plan)
    assert validation["valid"] is False
    assert "development_summary_contains_raw_or_per_case_fields" in validation["errors"]


def test_historical_operational_failure_without_stage_remains_valid() -> None:
    plan, *_ = _inputs()
    summary = _operational_failure_summary(plan=plan, failure_code="ValueError")
    assert "failure_stage" not in summary
    assert validate_development_summary(summary, plan=plan)["valid"] is True


def test_authorized_execution_wraps_reference_generation_failure_with_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, redesign, generator, analysis, formal = _inputs()

    def fail_generation(*args: object, **kwargs: object) -> list[dict]:
        raise ValueError("synthetic reserved-generation failure")

    monkeypatch.setattr(
        "neural_geometry.known_geometry_stage2g_v2_development_runner._generate_subrole_bundles",
        fail_generation,
    )
    with pytest.raises(Stage2GV2DevelopmentStageError) as captured:
        execute_development(
            plan=plan,
            repo_root=REPO_ROOT,
            redesign_spec=redesign,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
            authorize_stage2g_v2_development_execution=True,
        )
    assert captured.value.stage == "reference_fit_support_generation"
    assert captured.value.failure_code == "ValueError"


def test_summary_package_is_exact_and_tamper_evident(tmp_path: Path) -> None:
    plan, *_ = _inputs()
    report_dir = tmp_path / "summary"
    report_dir.mkdir()
    summary = _failed_summary(plan)
    summary_path = report_dir / SUMMARY_FILENAME
    write_json_object(summary_path, summary)
    write_json_object(
        report_dir / MANIFEST_FILENAME,
        build_package_manifest(summary_path, summary),
    )
    assert validate_development_package(
        report_dir,
        repo_root=REPO_ROOT,
        plan=plan,
    )["valid"] is True
    (report_dir / "unexpected.json").write_text("{}\n", encoding="utf-8")
    assert validate_development_package(
        report_dir,
        repo_root=REPO_ROOT,
        plan=plan,
    )["valid"] is False


def test_authorized_operational_failure_is_preserved_as_exact_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, redesign, generator, analysis, formal = _inputs()

    def fail_execution(**kwargs: object) -> dict:
        raise Stage2GV2DevelopmentStageError(
            "candidate_scoring_and_ood_reference_fit",
            ValueError("synthetic operational failure"),
        )

    monkeypatch.setattr(
        "neural_geometry.known_geometry_stage2g_v2_development_runner.execute_development",
        fail_execution,
    )
    output_dir = tmp_path / "operational-failure"
    paths = write_development_package(
        plan=plan,
        repo_root=REPO_ROOT,
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
        formal_metric_protocol=formal,
        output_dir=output_dir,
        authorize_stage2g_v2_development_execution=True,
    )
    validation = validate_development_package(
        Path(paths["report_dir"]),
        repo_root=REPO_ROOT,
        plan=plan,
    )
    summary = load_json_object(Path(paths["summary"]))
    assert validation["valid"] is True
    assert validation["outcome_status"] == "FAIL_OPERATIONAL"
    assert summary["failure_code"] == "ValueError"
    assert summary["failure_stage"] == "candidate_scoring_and_ood_reference_fit"
    assert summary["retry_under_same_contract_authorized"] is False
    assert summary["raw_payloads_persisted"] is False


def test_unauthorized_execution_cli_creates_no_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan, redesign, generator, analysis, _ = _inputs()
    plan_dir = tmp_path / "plan"
    write_stage2g_v2_development_plan_package(
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
        output_dir=plan_dir,
        repo_root=REPO_ROOT,
    )
    output_dir = tmp_path / "execution"
    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--plan-dir",
                str(plan_dir),
                "--output-dir",
                str(output_dir),
            ]
        )
    output = capsys.readouterr().out
    assert '"valid": false' in output
    assert "explicit execution authorization" in output
    assert not output_dir.exists()


def test_runner_validation_cli_performs_preflight_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    validate_main(["--repo-root", str(REPO_ROOT)])
    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"reserved_support_generated": false' in output
    assert '"check_support_read": false' in output
    assert AUTHORIZATION_FLAG in output
