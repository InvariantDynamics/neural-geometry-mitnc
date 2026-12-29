from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object, write_json_object
from neural_geometry.known_geometry_v2_development_plan import (
    REPORT_FILENAME as PLAN_FILENAME,
    write_known_geometry_v2_development_plan_package,
)
from neural_geometry.known_geometry_v2_development_runner import (
    AUTHORIZATION_FLAG,
    DEVELOPMENT_RUNNER_IMPLEMENTATION_ID,
    EXPECTED_PACKAGE_FILES,
    MANIFEST_FILENAME,
    RUNNER_CONFIGURATION,
    SUMMARY_FILENAME,
    _seed_contract,
    _summary_base,
    build_development_runner_preflight,
    build_package_manifest,
    execute_development_sensitivity,
    main,
    select_max_margin_midpoint,
    summarize_check_cell,
    validate_development_sensitivity_package,
    validate_development_summary,
    validate_main,
    write_development_sensitivity_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
V1_PROTOCOL_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)
V1_ANALYSIS_SPEC_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json"
)
FORMAL_METRIC_PROTOCOL_PATH = (
    REPO_ROOT / "protocols/metric_contracts/sno_formal_metrics_v1.json"
)
V2_REDESIGN_SPEC_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json"
)


def _inputs() -> tuple[dict, dict, dict, dict]:
    return (
        load_json_object(V2_REDESIGN_SPEC_PATH),
        load_json_object(V1_PROTOCOL_PATH),
        load_json_object(V1_ANALYSIS_SPEC_PATH),
        load_json_object(FORMAL_METRIC_PROTOCOL_PATH),
    )


def _write_plan_package(output_dir: Path) -> dict:
    redesign, protocol, analysis, _ = _inputs()
    write_known_geometry_v2_development_plan_package(
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )
    return load_json_object(output_dir / PLAN_FILENAME)


def _diagnostics() -> list[dict]:
    return [
        {
            "ablation_id": "observed_score_candidate_v1_replay",
            "eligibility": "diagnostic_only",
            "promotion_eligible": False,
        },
        {
            "ablation_id": "one_scale_per_family",
            "eligibility": "diagnostic_only",
            "promotion_eligible": False,
        },
    ]


def _passing_summary(plan: dict) -> dict:
    cells = [
        {
            "cell_id": cell["cell_id"],
            "check_case_count": cell["check_case_count"],
            "check_pair_observation_count": cell[
                "check_pair_observation_count"
            ],
            "exact_control_decisions_passed": True,
            "minimum_two_sided_class_margin": 0.1,
        }
        for cell in plan["nuisance_matrix"]["cells"]
    ]
    return _summary_base(
        plan=plan,
        fit_support_digest="a" * 64,
        check_support_digest="b" * 64,
        global_scale=1.0,
        global_threshold=0.5,
        cell_summaries=cells,
        minimum_margin=0.1,
        exact_decisions=True,
        diagnostics=_diagnostics(),
        outcome_status="PASS_DEVELOPMENT_GATE",
        executed_case_count=1152,
        executed_pair_count=106368,
    )


def test_runner_preflight_is_plan_bound_and_payload_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_dir = tmp_path / "plan"
    plan = _write_plan_package(plan_dir)
    redesign, protocol, analysis, formal = _inputs()

    def forbid_generation(**_: object) -> tuple[list[float], list[float], dict]:
        raise AssertionError("preflight must not generate a development case")

    monkeypatch.setattr(
        "neural_geometry.known_geometry_v2_development_runner._v2_case_vectors",
        forbid_generation,
    )
    preflight = build_development_runner_preflight(
        plan=plan,
        plan_dir=plan_dir,
        repo_root=REPO_ROOT,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        formal_metric_protocol=formal,
    )

    assert preflight["valid"] is True
    assert preflight["development_runner_ready"] is True
    assert preflight["runner_implementation_id"] == DEVELOPMENT_RUNNER_IMPLEMENTATION_ID
    assert preflight["development_plan_id"] == plan["development_plan_id"]
    assert preflight["development_plan_canonical_sha256"] == canonical_json_sha256(plan)
    assert preflight["required_authorization_flag"] == AUTHORIZATION_FLAG
    assert preflight["development_execution_authorized"] is False
    assert preflight["development_payloads_generated"] is False
    assert preflight["v1_primary_payloads_read"] is False


def test_runner_refuses_execution_before_generation_without_exact_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_dir = tmp_path / "plan"
    plan = _write_plan_package(plan_dir)
    redesign, protocol, analysis, formal = _inputs()

    def forbid_generation(**_: object) -> tuple[list[float], list[float], dict]:
        raise AssertionError("unauthorized execution reached development generation")

    monkeypatch.setattr(
        "neural_geometry.known_geometry_v2_development_runner._v2_case_vectors",
        forbid_generation,
    )
    with pytest.raises(ValueError, match="explicit execution authorization"):
        execute_development_sensitivity(
            plan=plan,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
            authorize_v2_development_sensitivity_execution=False,
        )

    output_dir = tmp_path / "execution"
    with pytest.raises(ValueError, match="explicit execution authorization"):
        write_development_sensitivity_package(
            plan=plan,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
            output_dir=output_dir,
            repo_root=REPO_ROOT,
            authorize_v2_development_sensitivity_execution=False,
        )
    assert not output_dir.exists()


def test_max_margin_midpoint_requires_strict_rounded_separation() -> None:
    separated = select_max_margin_midpoint(
        [
            {"expected_decision": "PRESERVE", "primary_metric_value": 0.9},
            {"expected_decision": "PRESERVE", "primary_metric_value": 0.8},
            {"expected_decision": "REJECT", "primary_metric_value": 0.4},
            {"expected_decision": "REJECT", "primary_metric_value": 0.3},
        ]
    )
    overlapping = select_max_margin_midpoint(
        [
            {"expected_decision": "PRESERVE", "primary_metric_value": 0.4},
            {"expected_decision": "REJECT", "primary_metric_value": 0.5},
        ]
    )

    assert separated["strict_separation"] is True
    assert separated["candidate"] == 0.6
    assert separated["minimum_two_sided_fit_margin"] == pytest.approx(0.2)
    assert overlapping["strict_separation"] is False
    assert overlapping["candidate"] is None


def test_check_cell_summary_applies_abstention_before_global_threshold() -> None:
    records = [
        {
            "condition_id": "cycle_identity",
            "family_id": "stochastic_cycle",
            "expected_decision": "PRESERVE",
            "primary_metric_value": 0.9,
            "pair_count": 1,
        },
        {
            "condition_id": "cycle_axis_collapse",
            "family_id": "stochastic_cycle",
            "expected_decision": "REJECT",
            "primary_metric_value": 0.2,
            "pair_count": 1,
        },
        {
            "condition_id": "line_identity",
            "family_id": "stochastic_line",
            "expected_decision": "PRESERVE",
            "primary_metric_value": 0.8,
            "pair_count": 1,
        },
        {
            "condition_id": "line_point_collapse",
            "family_id": "stochastic_line",
            "expected_decision": "REJECT",
            "primary_metric_value": 0.1,
            "pair_count": 1,
        },
        {
            "condition_id": "no_geometry_control",
            "family_id": "no_geometry",
            "expected_decision": "REJECT",
            "primary_metric_value": 0.3,
            "pair_count": 1,
        },
        {
            "condition_id": "stratified_out_of_recognition_library",
            "family_id": "stochastic_stratified",
            "expected_decision": "ABSTAIN",
            "primary_metric_value": 0.99,
            "pair_count": 1,
        },
    ]
    summary = summarize_check_cell(
        cell={
            "cell_id": "development_nuisance_cell_test",
            "observation_noise_amplitude": 0.0,
            "missing_point_count": 0,
        },
        metric_records=records,
        threshold=0.5,
    )

    assert summary["exact_control_decisions_passed"] is True
    assert summary["matched_decision_count"] == 6
    assert summary["actual_decision_counts"] == {
        "PRESERVE": 2,
        "REJECT": 3,
        "ABSTAIN": 1,
    }
    assert summary["out_of_library_abstention_rate"] == 1.0
    assert summary["minimum_two_sided_class_margin"] == pytest.approx(0.2)


def test_runner_seed_binding_uses_only_frozen_development_namespaces(
    tmp_path: Path,
) -> None:
    plan = _write_plan_package(tmp_path / "plan")

    assert _seed_contract(plan, 0) == {
        "control_transform": 5301,
        "latent_generation": 5001,
        "missingness": 5201,
        "observation_noise": 5101,
    }
    assert _seed_contract(plan, 15) == {
        "control_transform": 5316,
        "latent_generation": 5016,
        "missingness": 5216,
        "observation_noise": 5116,
    }
    assert RUNNER_CONFIGURATION["reserved_v2_split_access"] == "forbidden"


def test_summary_validator_accepts_digest_only_pass_shape_and_rejects_leaks(
    tmp_path: Path,
) -> None:
    plan = _write_plan_package(tmp_path / "plan")
    summary = _passing_summary(plan)

    valid = validate_development_summary(summary, plan=plan)
    assert valid["valid"] is True
    assert valid["errors"] == []
    assert valid["development_payloads_recomputed"] is False

    tampered = deepcopy(summary)
    tampered["observed_values"] = [0.1]
    tampered["v1_primary_payloads_read"] = True
    invalid = validate_development_summary(tampered, plan=plan)
    assert invalid["valid"] is False
    assert "development_summary_contains_raw_or_per_case_fields" in invalid["errors"]
    assert "development_summary_boundary_flag_mismatch" in invalid["errors"]
    assert "development_execution_id_mismatch" in invalid["errors"]


def test_summary_package_validates_exact_files_and_manifest_tampering(
    tmp_path: Path,
) -> None:
    plan = _write_plan_package(tmp_path / "plan")
    summary = _passing_summary(plan)
    report_dir = tmp_path / "execution-package"
    report_dir.mkdir()
    summary_path = report_dir / SUMMARY_FILENAME
    write_json_object(summary_path, summary)
    write_json_object(
        report_dir / MANIFEST_FILENAME,
        build_package_manifest(summary_path, summary),
    )

    valid = validate_development_sensitivity_package(
        report_dir,
        repo_root=REPO_ROOT,
        plan=plan,
    )
    assert valid["valid"] is True
    assert set(path.name for path in report_dir.iterdir()) == EXPECTED_PACKAGE_FILES

    manifest = load_json_object(report_dir / MANIFEST_FILENAME)
    manifest["outcome_status"] = "FAIL_DEVELOPMENT_GATE"
    (report_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    invalid = validate_development_sensitivity_package(
        report_dir,
        repo_root=REPO_ROOT,
        plan=plan,
    )
    assert invalid["valid"] is False
    assert "package_manifest_does_not_match_summary" in invalid["errors"]


def test_runner_clis_preflight_and_refuse_unauthorized_execution(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan_dir = tmp_path / "plan"
    _write_plan_package(plan_dir)

    validate_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--plan-dir",
            str(plan_dir),
        ]
    )
    preflight_output = capsys.readouterr().out
    assert '"valid": true' in preflight_output
    assert '"development_runner_ready": true' in preflight_output
    assert '"development_payloads_generated": false' in preflight_output
    assert AUTHORIZATION_FLAG in preflight_output

    output_dir = tmp_path / "unauthorized-execution"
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
    refusal_output = capsys.readouterr().out
    assert '"valid": false' in refusal_output
    assert "explicit execution authorization" in refusal_output
    assert '"development_payloads_generated": false' in refusal_output
    assert not output_dir.exists()
