from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

import neural_geometry.known_geometry_primary_evaluation as primary_module
from neural_geometry.artifact_io import (
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.known_geometry_analysis_spec import (
    ANALYSIS_SPEC_PATH,
    FORMAL_METRIC_PROTOCOL_PATH,
    KNOWN_GEOMETRY_PROTOCOL_PATH,
)
from neural_geometry.known_geometry_calibration_lock import (
    build_known_geometry_calibration_lock,
)
from neural_geometry.known_geometry_generator import build_generator_validation_report
from neural_geometry.known_geometry_primary_evaluation import (
    EXPECTED_PACKAGE_FILES,
    MANIFEST_FILENAME,
    NONHELDOUT_VALIDATION_ROLE,
    PRIMARY_EVALUATION_CLAIM_CLASSIFICATION,
    PRIMARY_EVALUATION_SCHEMA_VERSION,
    PRIMARY_PROHIBITED_PERSISTED_FIELDS,
    PRIMARY_SPLIT_ROLE,
    REPORT_FILENAME,
    _assemble_success_report,
    _metric_calculation_sha256,
    build_package_manifest,
    build_primary_evaluator_validation,
    calculate_cluster_bootstrap,
    execute_primary_evaluation,
    main,
    score_known_geometry_support,
    validate_main,
    validate_primary_evaluation_package,
    validate_primary_evaluation_report,
    write_primary_evaluation_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, dict, dict, dict]:
    protocol = load_json_object(REPO_ROOT / KNOWN_GEOMETRY_PROTOCOL_PATH)
    formal = load_json_object(REPO_ROOT / FORMAL_METRIC_PROTOCOL_PATH)
    generator = build_generator_validation_report(protocol)
    analysis = load_json_object(REPO_ROOT / ANALYSIS_SPEC_PATH)
    lock = build_known_geometry_calibration_lock(
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
    )
    return protocol, formal, generator, analysis, lock


def _field_names(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*(_field_names(child) for child in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_field_names(child) for child in value), set())
    return set()


def _synthetic_primary_records(*, failed_preserving_case: bool = False) -> list[dict]:
    protocol, _, _, _, lock = _inputs()
    condition_map = {
        condition["condition_id"]: condition for condition in protocol["conditions"]
    }
    records: list[dict] = []
    for condition_id in sorted(condition_map):
        condition = condition_map[condition_id]
        for latent_index in (0, 1):
            if condition["role"] == "PRESERVING_CONTROL":
                ps_value = 0.99
            elif condition["role"] == "OUT_OF_LIBRARY":
                ps_value = 0.98
            else:
                ps_value = 0.1
            if failed_preserving_case and condition_id == "line_identity" and latent_index == 0:
                ps_value = 0.5
            pse_value = round(1.0 - ps_value, 12)
            support_sha = canonical_json_sha256(
                {"condition_id": condition_id, "latent_index": latent_index}
            )
            family_id = condition["family_id"]
            record = {
                "support_case_id": (
                    f"known_geometry_primary_evaluation_case_v1_{support_sha[:20]}"
                ),
                "support_case_canonical_sha256": support_sha,
                "split_role": PRIMARY_SPLIT_ROLE,
                "latent_index": latent_index,
                "latent_instance_id": (
                    f"primary_evaluation_{family_id}_{9000 + latent_index}"
                ),
                "condition_id": condition_id,
                "family_id": family_id,
                "control_role": condition["role"],
                "expected_decision": condition["expected_decision"],
                "support_case_hash_scope": (
                    "canonical_pair_ids_expected_values_and_observed_values"
                ),
                "observer_output_hash_scope": (
                    "canonical_point_ids_pair_ids_and_observed_values"
                ),
                "pair_count": 91,
                "observer_output_canonical_sha256": canonical_json_sha256(
                    {"observer": condition_id, "latent_index": latent_index}
                ),
                "scoring_support_canonical_sha256": support_sha,
                "matched_control_group_id": condition.get("matched_control_group_id"),
                "metric_id": "PS_v1",
                "metric_direction": "higher_is_better",
                "PS_v1": ps_value,
                "PSE_v1": pse_value,
            }
            if condition["role"] == "OUT_OF_LIBRARY":
                actual_decision = "ABSTAIN"
            else:
                actual_decision = (
                    "PRESERVE"
                    if ps_value >= lock["selected_PS_v1_threshold"]
                    else "REJECT"
                )
            record["actual_decision"] = actual_decision
            record["decision_match"] = actual_decision == condition["expected_decision"]
            record["metric_calculation_canonical_sha256"] = (
                _metric_calculation_sha256(
                    record,
                    scale=lock["selected_PS_v1_scale"],
                )
            )
            records.append(record)
    return records


def _success_report(*, failed_preserving_case: bool = False) -> dict:
    protocol, formal, generator, analysis, lock = _inputs()
    return _assemble_success_report(
        _synthetic_primary_records(failed_preserving_case=failed_preserving_case),
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        calibration_lock=lock,
    )


def test_preflight_validation_reads_metric_training_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, formal, generator, analysis, lock = _inputs()
    observed_roles: list[str] = []
    original = primary_module.known_geometry_case_vectors

    def wrapped(**kwargs: object) -> tuple[list[float], list[float], dict]:
        observed_roles.append(str(kwargs["split_role"]))
        return original(**kwargs)

    monkeypatch.setattr(primary_module, "known_geometry_case_vectors", wrapped)
    validation = build_primary_evaluator_validation(
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        calibration_lock=lock,
    )

    assert validation["valid"] is True
    assert validation["validation_case_count"] == 12
    assert validation["validation_pair_count"] == 1092
    assert validation["held_out_payloads_read"] is False
    assert validation["primary_evaluation_executed"] is False
    assert set(observed_roles) == {NONHELDOUT_VALIDATION_ROLE}


def test_nonheldout_scorer_is_complete_deterministic_and_raw_free() -> None:
    protocol, _, _, analysis, lock = _inputs()
    first = score_known_geometry_support(
        protocol=protocol,
        analysis_spec=analysis,
        calibration_lock=lock,
        split_role=NONHELDOUT_VALIDATION_ROLE,
    )
    second = score_known_geometry_support(
        protocol=protocol,
        analysis_spec=analysis,
        calibration_lock=lock,
        split_role=NONHELDOUT_VALIDATION_ROLE,
    )

    assert first == second
    assert len(first) == 12
    assert {record["latent_index"] for record in first} == {0, 1}
    assert {record["split_role"] for record in first} == {NONHELDOUT_VALIDATION_ROLE}
    assert PRIMARY_PROHIBITED_PERSISTED_FIELDS.isdisjoint(_field_names(first))


def test_primary_and_replication_support_require_or_refuse_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, _, _, analysis, lock = _inputs()
    called = False

    def forbidden_call(**_: object) -> tuple[list[float], list[float], dict]:
        nonlocal called
        called = True
        raise AssertionError("held-out helper must not be reached")

    monkeypatch.setattr(primary_module, "known_geometry_case_vectors", forbidden_call)
    with pytest.raises(ValueError, match="explicit one-shot authorization"):
        score_known_geometry_support(
            protocol=protocol,
            analysis_spec=analysis,
            calibration_lock=lock,
            split_role=PRIMARY_SPLIT_ROLE,
        )
    with pytest.raises(ValueError, match="forbids calibration and replication"):
        score_known_geometry_support(
            protocol=protocol,
            analysis_spec=analysis,
            calibration_lock=lock,
            split_role="REPLICATION",
        )
    assert called is False


def test_execute_requires_explicit_authorization_before_primary_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, formal, generator, analysis, lock = _inputs()
    called = False

    def forbidden_score(**_: object) -> list[dict]:
        nonlocal called
        called = True
        raise AssertionError("primary scorer must not be reached")

    monkeypatch.setattr(primary_module, "score_known_geometry_support", forbidden_score)
    with pytest.raises(ValueError, match="explicit one-shot"):
        execute_primary_evaluation(
            protocol=protocol,
            formal_metric_protocol=formal,
            generator_validation=generator,
            analysis_spec=analysis,
            calibration_lock=lock,
            authorize_one_shot_primary_evaluation=False,
        )
    assert called is False


def test_execution_failure_is_preserved_without_retry_or_raw_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, formal, generator, analysis, lock = _inputs()

    def failed_score(**_: object) -> list[dict]:
        raise ValueError("synthetic scorer failure")

    monkeypatch.setattr(primary_module, "score_known_geometry_support", failed_score)
    report = execute_primary_evaluation(
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        calibration_lock=lock,
        authorize_one_shot_primary_evaluation=True,
    )
    validation = validate_primary_evaluation_report(
        report,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        calibration_lock=lock,
    )

    assert report["outcome_status"] == "FAIL_EXECUTION"
    assert report["primary_evaluation_passed"] is False
    assert report["replication_prerequisite_satisfied"] is False
    assert report["stage_scope"]["primary_evaluation_execution_count"] == 1
    assert report["execution_errors"] == [
        {"failure_code": "primary_evaluation_execution_error:ValueError"}
    ]
    assert PRIMARY_PROHIBITED_PERSISTED_FIELDS.isdisjoint(_field_names(report))
    assert validation["valid"] is True


def test_success_report_recomputes_controls_and_exact_cluster_bootstrap() -> None:
    report = _success_report()

    assert report["schema_version"] == PRIMARY_EVALUATION_SCHEMA_VERSION
    assert report["claim_classification"] == PRIMARY_EVALUATION_CLAIM_CLASSIFICATION
    assert report["primary_evaluation_passed"] is True
    assert report["outcome_status"] == "PASS"
    assert report["point_estimates"] == {
        "preserve_recall": 1.0,
        "reject_recall": 1.0,
        "balanced_accuracy": 1.0,
        "out_of_library_abstention_rate": 1.0,
    }
    assert report["primary_support"]["case_count"] == 12
    assert report["primary_support"]["pair_count"] == 1092
    assert len(report["primary_support"]["latent_instance_ids"]) == 8
    assert report["uncertainty"]["resampling_count"] == 10000
    assert set(report["uncertainty"]["family_cluster_counts"].values()) == {2}
    assert all(
        interval == {"point_estimate": 1.0, "lower": 1.0, "upper": 1.0}
        for interval in report["uncertainty"]["confidence_intervals"].values()
    )
    assert report["stage_scope"]["validation_recomputed_primary_payloads"] is False
    assert report["replication_executed"] is False
    assert report["scientific_claim_ready"] is False
    assert PRIMARY_PROHIBITED_PERSISTED_FIELDS.isdisjoint(_field_names(report))


def test_failed_control_is_preserved_and_blocks_replication_prerequisite() -> None:
    report = _success_report(failed_preserving_case=True)

    assert report["primary_evaluation_passed"] is False
    assert report["outcome_status"] == "FAIL_CONTROLS"
    assert report["replication_prerequisite_satisfied"] is False
    assert report["point_estimates"]["preserve_recall"] == 0.75
    assert report["point_estimates"]["balanced_accuracy"] == 0.875
    assert report["control_outcome"]["all_required_constraints_passed"] is False


def test_bootstrap_is_byte_deterministic_over_clustered_records() -> None:
    _, _, _, analysis, _ = _inputs()
    records = _synthetic_primary_records(failed_preserving_case=True)

    first = calculate_cluster_bootstrap(records, analysis_spec=analysis)
    second = calculate_cluster_bootstrap(records, analysis_spec=analysis)

    assert first == second
    assert first["randomness_id"] == "sha256_counter_modulo_v1"
    assert first["raw_bootstrap_distribution_persisted"] is False
    assert first["replication_interval_included"] is False
    assert first["bootstrap_distribution_canonical_sha256"]


def test_report_validation_rejects_metric_summary_or_scope_tampering() -> None:
    protocol, formal, generator, analysis, lock = _inputs()
    report = _success_report()
    assert validate_primary_evaluation_report(
        report,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        calibration_lock=lock,
    )["valid"] is True

    tampered = deepcopy(report)
    tampered["primary_metric_records"][0]["PS_v1"] = 0.0
    result = validate_primary_evaluation_report(
        tampered,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        calibration_lock=lock,
    )
    assert result["valid"] is False
    assert any(error.startswith("report_recomputation_error") for error in result["errors"])

    leaked = deepcopy(report)
    leaked["coordinates_2d"] = [[0.0, 0.0]]
    result = validate_primary_evaluation_report(
        leaked,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        calibration_lock=lock,
    )
    assert result["valid"] is False
    assert "primary_evaluation_contains_raw_or_forbidden_fields" in result["errors"]


def test_package_validator_uses_persisted_summaries_without_primary_reexecution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, formal, generator, analysis, lock = _inputs()
    report = _success_report()
    report_dir = tmp_path / "primary-package"
    report_dir.mkdir()
    report_path = report_dir / REPORT_FILENAME
    write_json_object(report_path, report)
    write_json_object(
        report_dir / MANIFEST_FILENAME,
        build_package_manifest(report_path, report),
    )

    def forbidden_score(**_: object) -> list[dict]:
        raise AssertionError("package validation must not reopen primary support")

    monkeypatch.setattr(primary_module, "score_known_geometry_support", forbidden_score)
    result = validate_primary_evaluation_package(
        report_dir,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        calibration_lock=lock,
    )

    assert {path.name for path in report_dir.iterdir()} == EXPECTED_PACKAGE_FILES
    assert result["valid"] is True
    assert result["validation_recomputed_primary_payloads"] is False

    (report_dir / "unexpected.txt").write_text("unexpected\n")
    result = validate_primary_evaluation_package(
        report_dir,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        calibration_lock=lock,
    )
    assert result["valid"] is False
    assert "package_file_set_mismatch" in result["errors"]


def test_writer_rejects_repo_or_nonempty_target_before_primary_scoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, formal, generator, analysis, lock = _inputs()
    called = False

    def forbidden_execute(**_: object) -> dict:
        nonlocal called
        called = True
        raise AssertionError("primary execution must not be reached")

    monkeypatch.setattr(primary_module, "execute_primary_evaluation", forbidden_execute)
    kwargs = {
        "protocol": protocol,
        "formal_metric_protocol": formal,
        "generator_validation": generator,
        "analysis_spec": analysis,
        "calibration_lock": lock,
        "repo_root": REPO_ROOT,
        "authorize_one_shot_primary_evaluation": True,
    }
    with pytest.raises(RuntimeError, match="refuse to write"):
        write_primary_evaluation_package(
            **kwargs,
            output_dir=REPO_ROOT / "forbidden-primary-package",
        )
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("keep\n")
    with pytest.raises(ValueError, match="absent or empty"):
        write_primary_evaluation_package(**kwargs, output_dir=nonempty)
    assert called is False


def test_validate_cli_preflight_never_reads_primary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, _, _, lock = _inputs()
    lock_path = tmp_path / "calibration_lock.json"
    write_json_object(lock_path, lock)
    observed_roles: list[str] = []
    original = primary_module.known_geometry_case_vectors

    def wrapped(**kwargs: object) -> tuple[list[float], list[float], dict]:
        observed_roles.append(str(kwargs["split_role"]))
        return original(**kwargs)

    monkeypatch.setattr(primary_module, "known_geometry_case_vectors", wrapped)
    validate_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--calibration-lock",
            str(lock_path),
        ]
    )

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"held_out_payloads_read": false' in output
    assert set(observed_roles) == {NONHELDOUT_VALIDATION_ROLE}


def test_build_cli_fails_without_explicit_authorization_before_primary_read(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, _, _, lock = _inputs()
    lock_path = tmp_path / "calibration_lock.json"
    write_json_object(lock_path, lock)
    called = False

    def forbidden_score(**_: object) -> list[dict]:
        nonlocal called
        called = True
        raise AssertionError("primary scorer must not be reached")

    monkeypatch.setattr(primary_module, "score_known_geometry_support", forbidden_score)
    output_dir = tmp_path / "unauthorized-primary"
    with pytest.raises(SystemExit):
        main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--calibration-lock",
                str(lock_path),
                "--output-dir",
                str(output_dir),
            ]
        )

    output = capsys.readouterr().out
    assert '"valid": false' in output
    assert "explicit one-shot PRIMARY_EVALUATION authorization is required" in output
    assert called is False
    assert output_dir.is_dir()
    assert list(output_dir.iterdir()) == []
