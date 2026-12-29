from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry import known_geometry_stage2g_training_calibration_runner as runner


REPO_ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json"
)
GENERATOR_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json"
)
ANALYSIS_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json"
)
FORMAL_PATH = REPO_ROOT / "protocols/metric_contracts/sno_formal_metrics_v1.json"


def _inputs() -> tuple[dict, dict, dict, dict]:
    return (
        load_json_object(PREREGISTRATION_PATH),
        load_json_object(GENERATOR_PATH),
        load_json_object(ANALYSIS_PATH),
        load_json_object(FORMAL_PATH),
    )


def _passing_metric_training_lock(preregistration: dict) -> dict:
    return runner._metric_training_lock(
        preregistration=preregistration,
        support_records=[{"support_case_id": index} for index in range(576)],
        selected_scale=1.125,
        selected_radius=0.25,
        topology_candidates=[0.1, 0.25, 0.5],
        pair_count=54000,
        outcome_status="PASS_METRIC_TRAINING_LOCK",
        failure_code=None,
    )


def _passing_calibration_lock(metric_training_lock: dict) -> dict:
    summaries = [
        {
            "cell_id": f"noise_{str(noise).replace('.', '_')}_missing_{missing}",
            "case_count": 432,
            "metric_case_count": 336,
            "balanced_accuracy": 1.0,
            "out_of_library_abstention_rate": 1.0,
            "topology_accuracy": 1.0,
        }
        for noise in (0.0, 0.0075, 0.015, 0.03)
        for missing in (0, 2, 4)
    ]
    return runner._calibration_lock(
        metric_training_lock=metric_training_lock,
        support_records=[{"support_case_id": index} for index in range(5184)],
        threshold_selection={
            "candidate": 0.55,
            "minimum_family_balanced_accuracy": 1.0,
            "global_balanced_accuracy": 1.0,
            "minimum_two_sided_class_margin": 0.25,
            "family_balanced_accuracy": {
                "stochastic_line": 1.0,
                "stochastic_cycle": 1.0,
                "stochastic_tree": 1.0,
            },
        },
        topology_selection={
            "candidate": 0.25,
            "minimum_topology_class_accuracy": 1.0,
            "macro_topology_class_accuracy": 1.0,
            "mean_edge_density": 0.2,
            "family_topology_accuracy": {
                "stochastic_line": 1.0,
                "stochastic_cycle": 1.0,
                "stochastic_tree": 1.0,
            },
        },
        cell_summaries=summaries,
        outcome_status="PASS_CALIBRATION_LOCK",
        failure_code=None,
    )


def _completed_failing_calibration_lock(metric_training_lock: dict) -> dict:
    lock = _passing_calibration_lock(metric_training_lock)
    summaries = deepcopy(lock["aggregate_cell_summaries"])
    summaries[0]["topology_accuracy"] = 0.9
    return runner._calibration_lock(
        metric_training_lock=metric_training_lock,
        support_records=[{"support_case_id": index} for index in range(5184)],
        threshold_selection=lock["PS_v1_threshold_selection_summary"],
        topology_selection=lock["topology_parameter_selection_summary"],
        cell_summaries=summaries,
        outcome_status="FAIL_CALIBRATION_LOCK",
        failure_code="calibration_gate_not_satisfied",
    )


def _write_package(path: Path, lock: dict, *, lock_kind: str) -> None:
    path.mkdir()
    filename = (
        runner.METRIC_TRAINING_LOCK_FILENAME
        if lock_kind == "metric_training"
        else runner.CALIBRATION_LOCK_FILENAME
    )
    lock_path = path / filename
    write_json_object(lock_path, lock)
    write_json_object(
        path / runner.MANIFEST_FILENAME,
        runner._package_manifest(
            lock_path=lock_path,
            lock=lock,
            lock_kind=lock_kind,
        ),
    )


def _frame(matrix: list[list[float]]) -> dict:
    return {
        "present_mask": [True] * len(matrix),
        "observer_distances": matrix,
    }


def test_runner_preflight_is_payload_free_and_freezes_workload_counts() -> None:
    preregistration, generator, analysis, formal = _inputs()

    preflight = runner.build_runner_preflight(
        preregistration=preregistration,
        generator_spec=generator,
        analysis_spec=analysis,
        formal_metric_protocol=formal,
    )

    assert preflight["valid"] is True
    assert preflight["metric_training_runner_ready"] is True
    assert preflight["calibration_runner_ready"] is True
    assert preflight["reserved_support_generated"] is False
    assert preflight["metric_values_read"] is False
    assert preflight["model_inference_used"] is False
    assert preflight["required_metric_training_authorization_flag"] == (
        "--authorize-stage2g-metric-training-execution"
    )
    assert preflight["required_calibration_authorization_flag"] == (
        "--authorize-stage2g-calibration-execution"
    )
    assert runner.RUNNER_CONFIGURATION["metric_training_case_count"] == 576
    assert runner.RUNNER_CONFIGURATION["calibration_case_count"] == 5184
    assert runner.RUNNER_CONFIGURATION["calibration_metric_case_count"] == 4032
    assert runner.RUNNER_CONFIGURATION["calibration_out_of_library_case_count"] == 1152
    assert runner.RUNNER_CONFIGURATION["topology_selection_case_count"] == 1728


def test_execution_guards_fire_before_reserved_generator_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preregistration, generator, analysis, formal = _inputs()

    def forbidden_generator(*args: object, **kwargs: object) -> dict:
        raise AssertionError("reserved generator must not be reached")

    monkeypatch.setattr(runner, "generate_reserved_bundle", forbidden_generator)

    with pytest.raises(ValueError, match="METRIC_TRAINING requires explicit"):
        runner.execute_metric_training(
            preregistration=preregistration,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
            authorize_metric_training_execution=False,
        )
    with pytest.raises(ValueError, match="CALIBRATION requires explicit"):
        runner.execute_calibration(
            preregistration=preregistration,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
            metric_training_lock=_passing_metric_training_lock(preregistration),
            authorize_calibration_execution=False,
        )


def test_unauthorized_execution_clis_create_no_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    metric_output = tmp_path / "metric-output"

    with pytest.raises(SystemExit):
        runner.metric_training_main(
            ["--repo-root", str(REPO_ROOT), "--output-dir", str(metric_output)]
        )

    assert not metric_output.exists()
    assert '"valid": false' in capsys.readouterr().out

    preregistration, _, _, _ = _inputs()
    metric_package = tmp_path / "metric-package"
    _write_package(
        metric_package,
        _passing_metric_training_lock(preregistration),
        lock_kind="metric_training",
    )
    calibration_output = tmp_path / "calibration-output"

    with pytest.raises(SystemExit):
        runner.calibration_main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--metric-training-report-dir",
                str(metric_package),
                "--output-dir",
                str(calibration_output),
            ]
        )

    assert not calibration_output.exists()
    assert '"valid": false' in capsys.readouterr().out


def test_ps_threshold_selection_uses_midpoint_and_declared_objective() -> None:
    records = [
        {"family_id": family, "expected_decision": decision, "PS_v1": value}
        for family in ("stochastic_line", "stochastic_cycle", "stochastic_tree")
        for decision, value in (
            ("REJECT", 0.2),
            ("REJECT", 0.3),
            ("PRESERVE", 0.8),
            ("PRESERVE", 0.9),
        )
    ]

    selected = runner.select_ps_threshold(records)

    assert selected["candidate"] == 0.55
    assert selected["minimum_family_balanced_accuracy"] == 1.0
    assert selected["global_balanced_accuracy"] == 1.0
    assert selected["minimum_two_sided_class_margin"] == 0.25


def test_topology_classifier_and_selector_use_only_thresholded_distances() -> None:
    path = _frame(
        [
            [0.0, 0.5, 2.0, 3.0],
            [0.5, 0.0, 0.5, 2.0],
            [2.0, 0.5, 0.0, 0.5],
            [3.0, 2.0, 0.5, 0.0],
        ]
    )
    cycle = _frame(
        [
            [0.0, 0.5, 2.0, 0.5],
            [0.5, 0.0, 0.5, 2.0],
            [2.0, 0.5, 0.0, 0.5],
            [0.5, 2.0, 0.5, 0.0],
        ]
    )
    tree = _frame(
        [
            [0.0, 0.5, 0.5, 0.5],
            [0.5, 0.0, 2.0, 2.0],
            [0.5, 2.0, 0.0, 2.0],
            [0.5, 2.0, 2.0, 0.0],
        ]
    )

    assert runner._threshold_graph_classification(path, threshold=0.5)[0] == "path_graph"
    assert runner._threshold_graph_classification(cycle, threshold=0.5)[0] == "cycle_graph"
    assert runner._threshold_graph_classification(tree, threshold=0.5)[0] == "tree_graph"

    records = [
        {
            "family_id": family,
            "expected_topology": expected,
            "observed_frame": frame,
        }
        for family, expected, frame in (
            ("stochastic_line", "path_graph", path),
            ("stochastic_cycle", "cycle_graph", cycle),
            ("stochastic_tree", "tree_graph", tree),
        )
    ]
    selection = runner.select_topology_parameter(records, [0.5, 2.0])

    assert selection["candidate"] == 0.5
    assert selection["minimum_topology_class_accuracy"] == 1.0


def test_metric_training_lock_validator_accepts_aggregate_lock_and_rejects_tampering() -> None:
    preregistration, _, _, _ = _inputs()
    lock = _passing_metric_training_lock(preregistration)

    assert runner.validate_metric_training_lock(
        lock, preregistration=preregistration
    )["valid"] is True

    raw_tamper = deepcopy(lock)
    raw_tamper["case_records"] = [{"PS_v1": 0.5}]
    raw_validation = runner.validate_metric_training_lock(
        raw_tamper, preregistration=preregistration
    )
    assert raw_validation["valid"] is False
    assert "metric_training_lock_contains_raw_or_per_case_fields" in raw_validation[
        "errors"
    ]

    digest_tamper = deepcopy(lock)
    digest_tamper["topology_adapter_candidate_values"] = [0.1, 0.4]
    digest_validation = runner.validate_metric_training_lock(
        digest_tamper, preregistration=preregistration
    )
    assert "topology_candidate_digest_mismatch" in digest_validation["errors"]
    assert "metric_training_lock_id_mismatch" in digest_validation["errors"]


def test_calibration_lock_validator_binds_training_lock_and_blocks_raw_or_primary_fields() -> None:
    preregistration, _, _, _ = _inputs()
    metric_lock = _passing_metric_training_lock(preregistration)
    calibration_lock = _passing_calibration_lock(metric_lock)

    assert runner.validate_calibration_lock(
        calibration_lock,
        preregistration=preregistration,
        metric_training_lock=metric_lock,
    )["valid"] is True

    tampered = deepcopy(calibration_lock)
    tampered["primary_result"] = {"gate": "PASS"}
    tampered["selected_PS_v1_scale"] = 99.0
    validation = runner.validate_calibration_lock(
        tampered,
        preregistration=preregistration,
        metric_training_lock=metric_lock,
    )
    assert validation["valid"] is False
    assert "calibration_lock_contains_raw_or_per_case_fields" in validation["errors"]
    assert "calibration_scale_binding_mismatch" in validation["errors"]
    assert "calibration_lock_id_mismatch" in validation["errors"]


def test_calibration_lock_validator_preserves_completed_gate_failure() -> None:
    preregistration, _, _, _ = _inputs()
    metric_lock = _passing_metric_training_lock(preregistration)
    calibration_lock = _completed_failing_calibration_lock(metric_lock)

    validation = runner.validate_calibration_lock(
        calibration_lock,
        preregistration=preregistration,
        metric_training_lock=metric_lock,
    )

    assert validation["valid"] is True

    unsupported_failure = deepcopy(calibration_lock)
    for row in unsupported_failure["aggregate_cell_summaries"]:
        row["topology_accuracy"] = 1.0
    unsupported_failure["calibration_lock_id"] = runner._lock_id(
        "stage2g_calibration_lock", unsupported_failure
    )
    invalid = runner.validate_calibration_lock(
        unsupported_failure,
        preregistration=preregistration,
        metric_training_lock=metric_lock,
    )

    assert invalid["valid"] is False
    assert "calibration_failure_gate_evidence_mismatch" in invalid["errors"]


def test_calibration_lock_validator_preserves_operational_failure() -> None:
    preregistration, _, _, _ = _inputs()
    metric_lock = _passing_metric_training_lock(preregistration)
    calibration_lock = runner._calibration_lock(
        metric_training_lock=metric_lock,
        support_records=[],
        threshold_selection=None,
        topology_selection=None,
        cell_summaries=[],
        outcome_status="FAIL_CALIBRATION_LOCK",
        failure_code="ValueError:synthetic operational failure",
    )

    assert runner.validate_calibration_lock(
        calibration_lock,
        preregistration=preregistration,
        metric_training_lock=metric_lock,
    )["valid"] is True


def test_exact_outside_git_lock_packages_validate_without_recomputation(
    tmp_path: Path,
) -> None:
    preregistration, _, _, _ = _inputs()
    metric_lock = _passing_metric_training_lock(preregistration)
    calibration_lock = _passing_calibration_lock(metric_lock)
    metric_package = tmp_path / "metric-package"
    calibration_package = tmp_path / "calibration-package"
    _write_package(metric_package, metric_lock, lock_kind="metric_training")
    _write_package(calibration_package, calibration_lock, lock_kind="calibration")

    metric_validation = runner.validate_lock_package(
        metric_package,
        repo_root=REPO_ROOT,
        preregistration=preregistration,
        lock_kind="metric_training",
    )
    calibration_validation = runner.validate_lock_package(
        calibration_package,
        repo_root=REPO_ROOT,
        preregistration=preregistration,
        lock_kind="calibration",
        metric_training_lock=metric_lock,
    )

    assert metric_validation["valid"] is True
    assert calibration_validation["valid"] is True
    assert metric_validation["reserved_support_recomputed"] is False
    assert calibration_validation["reserved_support_recomputed"] is False

    (metric_package / "unexpected").mkdir()
    invalid = runner.validate_lock_package(
        metric_package,
        repo_root=REPO_ROOT,
        preregistration=preregistration,
        lock_kind="metric_training",
    )
    assert invalid["valid"] is False
    assert "package_contains_nonfile_entry" in invalid["errors"]


def test_preflight_rejects_scale_semantics_or_digest_tampering() -> None:
    preregistration, generator, analysis, formal = _inputs()
    tampered = deepcopy(analysis)
    tampered["parameter_estimation"]["PS_v1_scale"]["estimator"] = (
        "median_of_positive_distances"
    )

    preflight = runner.build_runner_preflight(
        preregistration=preregistration,
        generator_spec=generator,
        analysis_spec=tampered,
        formal_metric_protocol=formal,
    )

    assert preflight["valid"] is False
    assert "stage2g_scale_estimator_mismatch" in preflight["errors"]
    assert "stage2g_analysis_digest_mismatch" in preflight["errors"]


def test_runner_validation_cli_performs_only_preflight(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner.validate_main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"reserved_support_generated": false' in output
    assert '"metric_values_read": false' in output
    assert '"primary_payloads_read": false' in output
    assert '"replication_payloads_read": false' in output
    assert '"model_inference_used": false' in output
