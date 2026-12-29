from __future__ import annotations

import hashlib
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.known_geometry_v2_calibration_runner import (
    LOCK_FILENAME as CALIBRATION_LOCK_FILENAME,
    MANIFEST_FILENAME as CALIBRATION_MANIFEST_FILENAME,
    _lock_base,
    _nuisance_cells as _calibration_cells,
    build_package_manifest as build_calibration_manifest,
)
from neural_geometry.known_geometry_v2_primary_evaluator import (
    MANIFEST_FILENAME as PRIMARY_MANIFEST_FILENAME,
    PRIMARY_ROLE,
    SUMMARY_FILENAME as PRIMARY_SUMMARY_FILENAME,
    _nuisance_cells as _primary_cells,
    _success_summary as _primary_success_summary,
    build_package_manifest as build_primary_manifest,
)
from neural_geometry.known_geometry_v2_replication_evaluator import (
    AUTHORIZATION_FLAG,
    EVALUATOR_CONFIGURATION,
    EXPECTED_PACKAGE_FILES,
    MANIFEST_FILENAME,
    REPLICATION_EVALUATOR_IMPLEMENTATION_ID,
    REPLICATION_ROLE,
    SUMMARY_FILENAME,
    _nuisance_cells,
    _seed_contract,
    _success_summary,
    build_package_manifest,
    build_replication_evaluator_preflight,
    execute_v2_replication,
    main,
    validate_main,
    validate_replication_package,
    validate_replication_summary,
    write_replication_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json"
)
V2_REDESIGN_SPEC_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json"
)
V1_PROTOCOL_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)
V1_ANALYSIS_SPEC_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json"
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


def _passing_calibration_cells(preregistration: dict) -> list[dict]:
    cells: list[dict] = []
    for cell in _calibration_cells(preregistration):
        cells.append(
            {
                "cell_id": cell["cell_id"],
                "observation_noise_amplitude": cell["observation_noise_amplitude"],
                "missing_point_count": cell["missing_point_count"],
                "threshold_fit_case_count": 96,
                "threshold_fit_pair_observation_count": (
                    96 * cell["pair_observation_count_per_case"]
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
        cell_summaries=_passing_calibration_cells(preregistration),
        minimum_margin=0.3,
        exact_decisions=True,
        gate_passed=True,
        outcome_status="PASS_CALIBRATION_GATE",
    )


def _synthetic_records(
    preregistration: dict,
    *,
    split: str,
    fail_one: bool = False,
) -> list[dict]:
    if split == "primary":
        cells = _primary_cells(preregistration)
        role = PRIMARY_ROLE
        seed_start = 7001
        id_prefix = "known_geometry_v2_primary_case_v1"
        latent_prefix = "v2_primary"
    else:
        cells = _nuisance_cells(preregistration)
        role = REPLICATION_ROLE
        seed_start = 8001
        id_prefix = "known_geometry_v2_replication_case_v1"
        latent_prefix = "v2_replication"
    families = {
        "cycle_axis_collapse": ("stochastic_cycle", "REJECT"),
        "cycle_identity": ("stochastic_cycle", "PRESERVE"),
        "line_identity": ("stochastic_line", "PRESERVE"),
        "line_point_collapse": ("stochastic_line", "REJECT"),
        "no_geometry_control": ("no_geometry", "REJECT"),
        "stratified_out_of_recognition_library": (
            "stochastic_stratified",
            "ABSTAIN",
        ),
    }
    records: list[dict] = []
    failed = False
    for cell in cells:
        for cluster_index in range(16):
            for condition_id, (family_id, expected) in families.items():
                label = f"{role}|{cell['cell_id']}|{cluster_index}|{condition_id}"
                digest = hashlib.sha256(label.encode()).hexdigest()
                actual = expected
                value = 0.9 if expected != "REJECT" else 0.2
                if fail_one and not failed and expected == "PRESERVE":
                    failed = True
                    actual = "REJECT"
                    value = 0.4
                records.append(
                    {
                        "support_case_id": f"{id_prefix}_{digest[:20]}",
                        "support_case_canonical_sha256": digest,
                        "support_role": role,
                        "cluster_index": cluster_index,
                        "cell_id": cell["cell_id"],
                        "condition_id": condition_id,
                        "family_id": family_id,
                        "control_role": expected,
                        "expected_decision": expected,
                        "latent_instance_id": (
                            f"{latent_prefix}_{family_id}_{seed_start + cluster_index}"
                        ),
                        "pair_count": cell["pair_observation_count_per_case"],
                        "observer_output_canonical_sha256": "c" * 64,
                        "scoring_support_canonical_sha256": "d" * 64,
                        "nuisance_configuration_canonical_sha256": "e" * 64,
                        "primary_metric_value": value,
                        "companion_audit_metric_value": 1.0 - value,
                        "metric_calculation_canonical_sha256": "f" * 64,
                        "actual_decision": actual,
                    }
                )
    return records


def _passing_primary(preregistration: dict, lock: dict) -> dict:
    return _primary_success_summary(
        _synthetic_records(preregistration, split="primary"),
        preregistration=preregistration,
        calibration_lock=lock,
    )


def _write_input_packages(
    tmp_path: Path, preregistration: dict
) -> tuple[Path, Path, dict, dict]:
    calibration_dir = tmp_path / "calibration-package"
    calibration_dir.mkdir()
    lock = _passing_lock(preregistration)
    lock_path = calibration_dir / CALIBRATION_LOCK_FILENAME
    write_json_object(lock_path, lock)
    write_json_object(
        calibration_dir / CALIBRATION_MANIFEST_FILENAME,
        build_calibration_manifest(lock_path, lock),
    )
    primary_dir = tmp_path / "primary-package"
    primary_dir.mkdir()
    primary = _passing_primary(preregistration, lock)
    primary_path = primary_dir / PRIMARY_SUMMARY_FILENAME
    write_json_object(primary_path, primary)
    write_json_object(
        primary_dir / PRIMARY_MANIFEST_FILENAME,
        build_primary_manifest(primary_path, primary),
    )
    return calibration_dir, primary_dir, lock, primary


def test_preflight_is_payload_free_and_binds_exact_passing_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preregistration, redesign, protocol, analysis, formal = _inputs()

    def forbid_replication_generation(**_: object) -> list[dict]:
        raise AssertionError("preflight must not generate replication support")

    monkeypatch.setattr(
        "neural_geometry.known_geometry_v2_replication_evaluator._score_replication_support",
        forbid_replication_generation,
    )
    software = build_replication_evaluator_preflight(
        preregistration=preregistration,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        formal_metric_protocol=formal,
    )
    assert software["valid"] is True
    assert software["replication_evaluator_software_ready"] is True
    assert software["calibration_lock_bound"] is False
    assert software["primary_package_bound"] is False
    assert software["replication_execution_preconditions_satisfied"] is False
    assert software["replication_payloads_read"] is False

    lock = _passing_lock(preregistration)
    primary = _passing_primary(preregistration, lock)
    bound = build_replication_evaluator_preflight(
        preregistration=preregistration,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        formal_metric_protocol=formal,
        calibration_lock=lock,
        primary_summary=primary,
    )
    assert bound["valid"] is True
    assert bound["replication_execution_preconditions_satisfied"] is True
    assert bound["evaluator_implementation_id"] == REPLICATION_EVALUATOR_IMPLEMENTATION_ID
    assert bound["required_authorization_flag"] == AUTHORIZATION_FLAG
    assert bound["replication_execution_authorized"] is False
    assert bound["primary_package_read"] is True
    assert bound["primary_payloads_read"] is False
    assert bound["replication_payloads_read"] is False


def test_preflight_rejects_contract_and_authorization_drift() -> None:
    preregistration, redesign, protocol, analysis, formal = _inputs()
    drifted = deepcopy(preregistration)
    drifted["replication_contract"]["required_authorization_flag"] = (
        "--unsafe-replication"
    )
    result = build_replication_evaluator_preflight(
        preregistration=drifted,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        formal_metric_protocol=formal,
    )
    assert result["valid"] is False
    assert "replication_authorization_flag_binding_mismatch" in result["errors"]
    assert "evaluator_preregistration_digest_mismatch" in result["errors"]


def test_seed_binding_uses_only_frozen_replication_namespaces() -> None:
    preregistration, *_ = _inputs()
    assert _seed_contract(preregistration, 0) == {
        "latent_generation": 8001,
        "observation_noise": 8101,
        "missingness": 8201,
        "control_transform": 8301,
    }
    assert _seed_contract(preregistration, 15) == {
        "latent_generation": 8016,
        "observation_noise": 8116,
        "missingness": 8216,
        "control_transform": 8316,
    }
    with pytest.raises(ValueError, match="outside replication support"):
        _seed_contract(preregistration, 16)


def test_execution_refuses_before_output_or_replication_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preregistration, redesign, protocol, analysis, formal = _inputs()
    lock = _passing_lock(preregistration)
    primary = _passing_primary(preregistration, lock)

    def forbid_replication_generation(**_: object) -> list[dict]:
        raise AssertionError("unauthorized execution reached replication generation")

    monkeypatch.setattr(
        "neural_geometry.known_geometry_v2_replication_evaluator._score_replication_support",
        forbid_replication_generation,
    )
    with pytest.raises(ValueError, match="explicit v2 execution authorization"):
        execute_v2_replication(
            preregistration=preregistration,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
            calibration_lock=lock,
            primary_summary=primary,
            authorize_v2_replication=False,
        )
    output_dir = tmp_path / "unauthorized-replication"
    with pytest.raises(ValueError, match="explicit v2 execution authorization"):
        write_replication_package(
            preregistration=preregistration,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
            calibration_lock=lock,
            primary_summary=primary,
            output_dir=output_dir,
            repo_root=REPO_ROOT,
            authorize_v2_replication=False,
        )
    assert not output_dir.exists()


def test_authorized_synthetic_execution_builds_aggregate_only_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preregistration, redesign, protocol, analysis, formal = _inputs()
    lock = _passing_lock(preregistration)
    primary = _passing_primary(preregistration, lock)
    records = _synthetic_records(preregistration, split="replication")
    monkeypatch.setattr(
        "neural_geometry.known_geometry_v2_replication_evaluator._score_replication_support",
        lambda **_: records,
    )
    summary = execute_v2_replication(
        preregistration=preregistration,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        formal_metric_protocol=formal,
        calibration_lock=lock,
        primary_summary=primary,
        authorize_v2_replication=True,
    )
    validation = validate_replication_summary(
        summary,
        preregistration=preregistration,
        calibration_lock=lock,
        primary_summary=primary,
    )
    assert validation["valid"] is True
    assert summary["outcome_status"] == "PASS_REPLICATION_GATE"
    assert summary["executed_case_count"] == 1152
    assert summary["executed_pair_observation_count"] == 106368
    assert summary["replication_gate_passed"] is True
    assert summary["primary_and_replication_pooling_performed"] is False
    assert summary["per_case_metric_rows_persisted"] is False
    assert "metric_records" not in summary


def test_authorized_execution_failure_is_preserved_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preregistration, redesign, protocol, analysis, formal = _inputs()
    lock = _passing_lock(preregistration)
    primary = _passing_primary(preregistration, lock)

    def fail_closed(**_: object) -> list[dict]:
        raise ValueError("synthetic nonfinite replication metric")

    monkeypatch.setattr(
        "neural_geometry.known_geometry_v2_replication_evaluator._score_replication_support",
        fail_closed,
    )
    summary = execute_v2_replication(
        preregistration=preregistration,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        formal_metric_protocol=formal,
        calibration_lock=lock,
        primary_summary=primary,
        authorize_v2_replication=True,
    )
    validation = validate_replication_summary(
        summary,
        preregistration=preregistration,
        calibration_lock=lock,
        primary_summary=primary,
    )
    assert validation["valid"] is True
    assert summary["outcome_status"] == "FAIL_REPLICATION_EXECUTION"
    assert summary["replication_gate_passed"] is False
    assert summary["retry_under_same_preregistration_authorized"] is False
    assert summary["next_step"] == "preserve_failure_and_stop_without_retry"


def test_summary_validator_rejects_leak_binding_and_margin_drift() -> None:
    preregistration, *_ = _inputs()
    lock = _passing_lock(preregistration)
    primary = _passing_primary(preregistration, lock)
    summary = _success_summary(
        _synthetic_records(preregistration, split="replication"),
        preregistration=preregistration,
        calibration_lock=lock,
        primary_summary=primary,
    )
    leaked = deepcopy(summary)
    leaked["metric_records"] = [{"primary_metric_value": 0.9}]
    validation = validate_replication_summary(
        leaked,
        preregistration=preregistration,
        calibration_lock=lock,
        primary_summary=primary,
    )
    assert validation["valid"] is False
    assert "replication_summary_contains_raw_or_per_case_fields" in validation["errors"]

    drifted = deepcopy(summary)
    drifted["primary_evaluation_binding"]["canonical_sha256"] = "0" * 64
    validation = validate_replication_summary(
        drifted,
        preregistration=preregistration,
        calibration_lock=lock,
        primary_summary=primary,
    )
    assert validation["valid"] is False
    assert "replication_summary_primary_evaluation_binding_mismatch" in validation[
        "errors"
    ]

    inconsistent = deepcopy(summary)
    inconsistent["nuisance_cell_summaries"][0]["minimum_preserve_score"] = 0.85
    validation = validate_replication_summary(
        inconsistent,
        preregistration=preregistration,
        calibration_lock=lock,
        primary_summary=primary,
    )
    assert validation["valid"] is False
    assert "replication_cell_margin_recomputation_mismatch" in validation["errors"]


def test_package_validator_enforces_exact_aggregate_package(tmp_path: Path) -> None:
    preregistration, *_ = _inputs()
    lock = _passing_lock(preregistration)
    primary = _passing_primary(preregistration, lock)
    summary = _success_summary(
        _synthetic_records(preregistration, split="replication"),
        preregistration=preregistration,
        calibration_lock=lock,
        primary_summary=primary,
    )
    report_dir = tmp_path / "replication-package"
    report_dir.mkdir()
    summary_path = report_dir / SUMMARY_FILENAME
    write_json_object(summary_path, summary)
    write_json_object(
        report_dir / MANIFEST_FILENAME,
        build_package_manifest(summary_path, summary),
    )
    validation = validate_replication_package(
        report_dir,
        repo_root=REPO_ROOT,
        preregistration=preregistration,
        calibration_lock=lock,
        primary_summary=primary,
    )
    assert validation["valid"] is True
    assert {path.name for path in report_dir.iterdir()} == EXPECTED_PACKAGE_FILES

    manifest = load_json_object(report_dir / MANIFEST_FILENAME)
    manifest["outcome_status"] = "FAIL_REPLICATION_GATE"
    write_json_object(report_dir / MANIFEST_FILENAME, manifest)
    validation = validate_replication_package(
        report_dir,
        repo_root=REPO_ROOT,
        preregistration=preregistration,
        calibration_lock=lock,
        primary_summary=primary,
    )
    assert validation["valid"] is False
    assert "package_manifest_does_not_match_summary" in validation["errors"]


def test_clis_preflight_and_refuse_unauthorized_execution(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    preregistration, *_ = _inputs()
    calibration_dir, primary_dir, _, _ = _write_input_packages(
        tmp_path, preregistration
    )
    validate_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--calibration-package-dir",
            str(calibration_dir),
            "--primary-package-dir",
            str(primary_dir),
        ]
    )
    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"replication_execution_preconditions_satisfied": true' in output
    assert '"primary_payloads_read": false' in output
    assert '"replication_payloads_read": false' in output
    assert AUTHORIZATION_FLAG in output

    output_dir = tmp_path / "unauthorized-replication"
    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--calibration-package-dir",
                str(calibration_dir),
                "--primary-package-dir",
                str(primary_dir),
                "--output-dir",
                str(output_dir),
            ]
        )
    refusal = capsys.readouterr().out
    assert '"valid": false' in refusal
    assert "explicit v2 execution authorization" in refusal
    assert '"replication_payloads_generated": false' in refusal
    assert not output_dir.exists()


def test_evaluator_configuration_matches_frozen_replication_contract() -> None:
    assert EVALUATOR_CONFIGURATION["expected_case_count"] == 1152
    assert EVALUATOR_CONFIGURATION["expected_pair_observation_count"] == 106368
    assert EVALUATOR_CONFIGURATION["expected_nuisance_cell_count"] == 12
    assert EVALUATOR_CONFIGURATION["expected_cluster_count_per_family"] == 16
    assert EVALUATOR_CONFIGURATION["primary_and_replication_pooling"] == "forbidden"
    assert EVALUATOR_CONFIGURATION["scale_or_threshold_refit"] == "forbidden"
