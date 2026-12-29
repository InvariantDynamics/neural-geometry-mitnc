from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.known_geometry_v2_calibration_runner import (
    AUTHORIZATION_FLAG,
    CALIBRATION_RUNNER_IMPLEMENTATION_ID,
    EXPECTED_PACKAGE_FILES,
    LOCK_FILENAME,
    MANIFEST_FILENAME,
    RUNNER_CONFIGURATION,
    SCALE_FIT_ROLE,
    THRESHOLD_FIT_ROLE,
    _lock_base,
    _nuisance_cells,
    _seed_contract,
    _summarize_calibration_cell,
    _support_role,
    build_calibration_runner_preflight,
    build_package_manifest,
    execute_v2_calibration,
    main,
    validate_calibration_lock,
    validate_calibration_package,
    validate_main,
    write_calibration_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json"
)
V2_REDESIGN_SPEC_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json"
)
V1_PROTOCOL_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)
V1_ANALYSIS_SPEC_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json"
)
FORMAL_METRIC_PROTOCOL_PATH = (
    REPO_ROOT / "protocols/metric_contracts/sno_formal_metrics_v1.json"
)


def _inputs() -> tuple[dict, dict, dict, dict, dict]:
    return (
        load_json_object(PREREGISTRATION_PATH),
        load_json_object(V2_REDESIGN_SPEC_PATH),
        load_json_object(V1_PROTOCOL_PATH),
        load_json_object(V1_ANALYSIS_SPEC_PATH),
        load_json_object(FORMAL_METRIC_PROTOCOL_PATH),
    )


def _passing_cells(preregistration: dict) -> list[dict]:
    cells: list[dict] = []
    for cell in _nuisance_cells(preregistration):
        threshold_case_count = cell["threshold_partition_case_count"]
        cells.append(
            {
                "cell_id": cell["cell_id"],
                "observation_noise_amplitude": cell[
                    "observation_noise_amplitude"
                ],
                "missing_point_count": cell["missing_point_count"],
                "threshold_fit_case_count": threshold_case_count,
                "threshold_fit_pair_observation_count": (
                    threshold_case_count * cell["pair_observation_count_per_case"]
                ),
                "expected_decision_counts": {
                    "PRESERVE": 32,
                    "REJECT": 48,
                    "ABSTAIN": 16,
                },
                "actual_decision_counts": {
                    "PRESERVE": 32,
                    "REJECT": 48,
                    "ABSTAIN": 16,
                },
                "matched_decision_count": 96,
                "exact_control_decisions_passed": True,
                "minimum_preserve_score": 0.8,
                "maximum_reject_score": 0.2,
                "preserve_margin": 0.3,
                "reject_margin": 0.3,
                "minimum_two_sided_class_margin": 0.3,
                "preserve_recall": 1.0,
                "reject_recall": 1.0,
                "balanced_accuracy": 1.0,
                "out_of_library_abstention_rate": 1.0,
                "family_specific_minimum_margins": [
                    {
                        "family_id": "stochastic_cycle",
                        "minimum_two_sided_class_margin": 0.3,
                    },
                    {
                        "family_id": "stochastic_line",
                        "minimum_two_sided_class_margin": 0.3,
                    },
                ],
            }
        )
    return cells


def _passing_lock(preregistration: dict) -> dict:
    return _lock_base(
        preregistration=preregistration,
        scale_support_digest="a" * 64,
        threshold_support_digest="b" * 64,
        selected_scale=1.0,
        selected_threshold=0.5,
        cell_summaries=_passing_cells(preregistration),
        minimum_margin=0.3,
        exact_decisions=True,
        gate_passed=True,
        outcome_status="PASS_CALIBRATION_GATE",
    )


def test_runner_preflight_is_preregistered_and_reserved_payload_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preregistration, redesign, protocol, analysis, formal = _inputs()

    def forbid_generation(**_: object) -> tuple[list[float], list[float], dict]:
        raise AssertionError("preflight must not generate a calibration case")

    monkeypatch.setattr(
        "neural_geometry.known_geometry_v2_calibration_runner._calibration_case_vectors",
        forbid_generation,
    )
    preflight = build_calibration_runner_preflight(
        preregistration=preregistration,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        formal_metric_protocol=formal,
    )

    assert preflight["valid"] is True
    assert preflight["calibration_runner_ready"] is True
    assert preflight["runner_implementation_id"] == CALIBRATION_RUNNER_IMPLEMENTATION_ID
    assert preflight["required_authorization_flag"] == AUTHORIZATION_FLAG
    assert preflight["calibration_execution_authorized"] is False
    assert preflight["calibration_payloads_generated"] is False
    assert preflight["calibration_payloads_read"] is False
    assert preflight["primary_payloads_read"] is False
    assert preflight["replication_payloads_read"] is False
    assert preflight["scientific_claim_ready"] is False


def test_preflight_rejects_preregistration_and_authorization_contract_drift() -> None:
    preregistration, redesign, protocol, analysis, formal = _inputs()
    drifted = deepcopy(preregistration)
    drifted["calibration_contract"]["execution_authorization"][
        "future_runner_requires_exact_flag"
    ] = "--unsafe-calibration"

    preflight = build_calibration_runner_preflight(
        preregistration=drifted,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        formal_metric_protocol=formal,
    )

    assert preflight["valid"] is False
    assert "calibration_authorization_flag_binding_mismatch" in preflight["errors"]
    assert "runner_preregistration_digest_mismatch" in preflight["errors"]


def test_seed_binding_uses_only_frozen_calibration_namespaces() -> None:
    preregistration, *_ = _inputs()

    assert _seed_contract(preregistration, 0) == {
        "latent_generation": 6001,
        "observation_noise": 6101,
        "missingness": 6201,
        "control_transform": 6301,
    }
    assert _seed_contract(preregistration, 31) == {
        "latent_generation": 6032,
        "observation_noise": 6132,
        "missingness": 6232,
        "control_transform": 6332,
    }
    assert _support_role(preregistration, 0) == SCALE_FIT_ROLE
    assert _support_role(preregistration, 15) == SCALE_FIT_ROLE
    assert _support_role(preregistration, 16) == THRESHOLD_FIT_ROLE
    assert _support_role(preregistration, 31) == THRESHOLD_FIT_ROLE
    with pytest.raises(ValueError, match="outside calibration support"):
        _seed_contract(preregistration, 32)


def test_runner_refuses_execution_before_output_or_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preregistration, redesign, protocol, analysis, formal = _inputs()

    def forbid_generation(**_: object) -> tuple[list[float], list[float], dict]:
        raise AssertionError("unauthorized execution reached calibration generation")

    monkeypatch.setattr(
        "neural_geometry.known_geometry_v2_calibration_runner._calibration_case_vectors",
        forbid_generation,
    )
    with pytest.raises(ValueError, match="explicit v2 execution authorization"):
        execute_v2_calibration(
            preregistration=preregistration,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
            authorize_v2_calibration_execution=False,
        )

    output_dir = tmp_path / "unauthorized-calibration"
    with pytest.raises(ValueError, match="explicit v2 execution authorization"):
        write_calibration_package(
            preregistration=preregistration,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
            output_dir=output_dir,
            repo_root=REPO_ROOT,
            authorize_v2_calibration_execution=False,
        )
    assert not output_dir.exists()


def test_lock_validator_accepts_aggregate_pass_and_rejects_leaks() -> None:
    preregistration, *_ = _inputs()
    lock = _passing_lock(preregistration)

    validation = validate_calibration_lock(lock, preregistration=preregistration)
    assert validation["valid"] is True
    assert lock["outcome_status"] == "PASS_CALIBRATION_GATE"
    assert lock["calibration_gate_passed"] is True
    assert lock["selected_PS_v1_threshold"] == 0.5
    assert lock["primary_payloads_read"] is False
    assert lock["replication_payloads_read"] is False

    leaked = deepcopy(lock)
    leaked["calibration_metric_records"] = [{"primary_metric_value": 0.9}]
    validation = validate_calibration_lock(leaked, preregistration=preregistration)
    assert validation["valid"] is False
    assert "calibration_lock_contains_raw_or_per_case_fields" in validation["errors"]

    contaminated = deepcopy(lock)
    contaminated["primary_payloads_read"] = True
    validation = validate_calibration_lock(
        contaminated,
        preregistration=preregistration,
    )
    assert validation["valid"] is False
    assert "calibration_lock_boundary_flag_mismatch" in validation["errors"]


def test_calibration_cell_summary_reports_class_specific_failure_recall() -> None:
    records = [
        {
            "expected_decision": "PRESERVE",
            "primary_metric_value": 0.8,
            "family_id": "stochastic_cycle",
            "pair_count": 1,
        },
        {
            "expected_decision": "PRESERVE",
            "primary_metric_value": 0.8,
            "family_id": "stochastic_line",
            "pair_count": 1,
        },
        {
            "expected_decision": "REJECT",
            "primary_metric_value": 0.2,
            "family_id": "stochastic_cycle",
            "pair_count": 1,
        },
        {
            "expected_decision": "REJECT",
            "primary_metric_value": 0.2,
            "family_id": "stochastic_line",
            "pair_count": 1,
        },
        {
            "expected_decision": "ABSTAIN",
            "primary_metric_value": 0.9,
            "family_id": "stochastic_stratified",
            "pair_count": 1,
        },
    ]
    summary = _summarize_calibration_cell(
        cell={
            "cell_id": "test_cell",
            "observation_noise_amplitude": 0.0,
            "missing_point_count": 0,
        },
        metric_records=records,
        threshold=0.85,
    )

    assert summary["exact_control_decisions_passed"] is False
    assert summary["preserve_recall"] == 0.0
    assert summary["reject_recall"] == 1.0
    assert summary["out_of_library_abstention_rate"] == 1.0
    assert summary["balanced_accuracy"] == 0.5


def test_lock_validator_preserves_class_separation_failure_shape() -> None:
    preregistration, *_ = _inputs()
    failure = _lock_base(
        preregistration=preregistration,
        scale_support_digest="c" * 64,
        threshold_support_digest="d" * 64,
        selected_scale=1.0,
        selected_threshold=None,
        cell_summaries=[],
        minimum_margin=None,
        exact_decisions=False,
        gate_passed=False,
        outcome_status="FAIL_CALIBRATION_CLASS_SEPARATION",
    )

    validation = validate_calibration_lock(
        failure,
        preregistration=preregistration,
    )
    assert validation["valid"] is True
    assert failure["retry_under_same_preregistration_authorized"] is False
    assert failure["next_step"] == "preserve_failure_and_stop_without_retry"


def test_package_validator_enforces_exact_aggregate_package(tmp_path: Path) -> None:
    preregistration, *_ = _inputs()
    report_dir = tmp_path / "calibration-package"
    report_dir.mkdir()
    lock = _passing_lock(preregistration)
    lock_path = report_dir / LOCK_FILENAME
    write_json_object(lock_path, lock)
    write_json_object(
        report_dir / MANIFEST_FILENAME,
        build_package_manifest(lock_path, lock),
    )

    validation = validate_calibration_package(
        report_dir,
        repo_root=REPO_ROOT,
        preregistration=preregistration,
    )
    assert validation["valid"] is True
    assert {path.name for path in report_dir.iterdir()} == EXPECTED_PACKAGE_FILES

    manifest = load_json_object(report_dir / MANIFEST_FILENAME)
    manifest["outcome_status"] = "FAIL_CALIBRATION_GATE"
    (report_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    validation = validate_calibration_package(
        report_dir,
        repo_root=REPO_ROOT,
        preregistration=preregistration,
    )
    assert validation["valid"] is False
    assert "package_manifest_does_not_match_lock" in validation["errors"]


def test_runner_clis_preflight_and_refuse_unauthorized_execution(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    validate_main(["--repo-root", str(REPO_ROOT)])
    preflight_output = capsys.readouterr().out
    assert '"valid": true' in preflight_output
    assert '"calibration_runner_ready": true' in preflight_output
    assert '"calibration_payloads_generated": false' in preflight_output
    assert AUTHORIZATION_FLAG in preflight_output

    output_dir = tmp_path / "unauthorized-calibration"
    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--output-dir",
                str(output_dir),
            ]
        )
    refusal_output = capsys.readouterr().out
    assert '"valid": false' in refusal_output
    assert "explicit v2 execution authorization" in refusal_output
    assert '"calibration_payloads_generated": false' in refusal_output
    assert not output_dir.exists()


def test_runner_configuration_matches_frozen_workload_and_package() -> None:
    assert RUNNER_CONFIGURATION["expected_case_count"] == 2304
    assert RUNNER_CONFIGURATION["expected_pair_observation_count"] == 212736
    assert RUNNER_CONFIGURATION["expected_scale_eligible_case_count"] == 384
    assert RUNNER_CONFIGURATION["expected_threshold_eligible_case_count"] == 960
    assert RUNNER_CONFIGURATION["persisted_file_set"] == sorted(
        EXPECTED_PACKAGE_FILES
    )
    assert RUNNER_CONFIGURATION["primary_or_replication_access"] == "forbidden"
