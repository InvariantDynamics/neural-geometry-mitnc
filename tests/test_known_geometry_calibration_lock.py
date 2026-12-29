from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_analysis_spec import (
    ANALYSIS_SPEC_PATH,
    FORMAL_METRIC_PROTOCOL_PATH,
    KNOWN_GEOMETRY_PROTOCOL_PATH,
)
from neural_geometry.known_geometry_calibration_lock import (
    CALIBRATION_LOCK_CLAIM_CLASSIFICATION,
    CALIBRATION_LOCK_SCHEMA_VERSION,
    EXPECTED_PACKAGE_FILES,
    LOCK_FILENAME,
    MANIFEST_FILENAME,
    PROHIBITED_PERSISTED_FIELDS,
    _observer_output,
    build_known_geometry_calibration_lock,
    main,
    select_calibration_threshold,
    validate_known_geometry_calibration_lock,
    validate_known_geometry_calibration_lock_package,
    validate_main,
    write_known_geometry_calibration_lock_package,
)
from neural_geometry.known_geometry_generator import (
    build_generator_validation_report,
    generate_condition_bundle,
    observer_adapter_input,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, dict, dict]:
    protocol = load_json_object(REPO_ROOT / KNOWN_GEOMETRY_PROTOCOL_PATH)
    formal = load_json_object(REPO_ROOT / FORMAL_METRIC_PROTOCOL_PATH)
    generator = build_generator_validation_report(protocol)
    analysis = load_json_object(REPO_ROOT / ANALYSIS_SPEC_PATH)
    return protocol, formal, generator, analysis


def _lock() -> dict:
    protocol, formal, generator, analysis = _inputs()
    return build_known_geometry_calibration_lock(
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
    )


def _field_names(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*(_field_names(child) for child in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_field_names(child) for child in value), set())
    return set()


def test_calibration_lock_freezes_exact_successful_ps_v1_parameters() -> None:
    lock = _lock()

    assert lock["schema_version"] == CALIBRATION_LOCK_SCHEMA_VERSION
    assert lock["claim_classification"] == CALIBRATION_LOCK_CLAIM_CLASSIFICATION
    assert lock["calibration_passed"] is True
    assert lock["selected_PS_v1_scale"] == 0.993041401022
    assert lock["selected_PS_v1_threshold"] == 0.956320231636
    assert lock["selection_result"]["candidate_count"] == 7
    assert lock["selection_result"]["hard_passing_candidate_count"] == 1
    assert [record["condition_id"] for record in lock["calibration_metric_records"]] == [
        "cycle_axis_collapse",
        "cycle_identity",
        "line_identity",
        "line_point_collapse",
        "no_geometry_control",
        "stratified_out_of_recognition_library",
    ]
    candidate_bytes = json.dumps(
        lock["candidate_objective_table"],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    assert lock["candidate_objective_table_canonical_sha256"] == hashlib.sha256(
        candidate_bytes
    ).hexdigest()


def test_calibration_lock_is_deterministic_raw_free_and_held_out_free() -> None:
    first = _lock()
    second = _lock()

    assert first == second
    assert PROHIBITED_PERSISTED_FIELDS.isdisjoint(_field_names(first))
    assert first["raw_payloads_persisted"] is False
    assert first["model_inference_used"] is False
    assert first["primary_evaluation_executed"] is False
    assert first["replication_executed"] is False
    assert first["held_out_evaluation_prerequisite_satisfied"] is True
    assert first["scientific_claim_ready"] is False


def test_calibration_scale_and_threshold_supports_are_disjoint_and_bound() -> None:
    lock = _lock()
    scale = lock["scale_support"]
    threshold = lock["threshold_support"]

    assert scale["split_role"] == threshold["split_role"] == "CALIBRATION"
    assert scale["latent_index"] == 0
    assert threshold["latent_index"] == 1
    assert scale["condition_ids"] == ["cycle_identity", "line_identity"]
    assert threshold["condition_ids"] == [
        "cycle_axis_collapse",
        "cycle_identity",
        "line_identity",
        "line_point_collapse",
        "no_geometry_control",
        "stratified_out_of_recognition_library",
    ]
    assert set(scale["latent_instance_ids"]).isdisjoint(threshold["latent_instance_ids"])
    assert lock["calibration_support"][
        "scale_threshold_latent_instance_overlap_count"
    ] == 0
    assert scale["pair_count"] == 182
    assert threshold["pair_count"] == 546


def test_threshold_selection_enforces_controls_equality_and_ool_abstention() -> None:
    lock = _lock()
    selected = [row for row in lock["candidate_objective_table"] if row["selected"]]

    assert len(selected) == 1
    selected_row = selected[0]
    assert selected_row["threshold"] == lock["selected_PS_v1_threshold"]
    assert selected_row["hard_constraints_passed"] is True
    assert selected_row["balanced_accuracy"] == 1.0
    assert selected_row["minimum_class_recall"] == 1.0
    assert {item["condition_id"]: item["decision"] for item in selected_row["decisions"]} == {
        "cycle_axis_collapse": "REJECT",
        "cycle_identity": "PRESERVE",
        "line_identity": "PRESERVE",
        "line_point_collapse": "REJECT",
        "no_geometry_control": "REJECT",
        "stratified_out_of_recognition_library": "ABSTAIN",
    }
    line_identity = next(
        record
        for record in lock["calibration_metric_records"]
        if record["condition_id"] == "line_identity"
    )
    assert line_identity["PS_v1"] == selected_row["threshold"]


def test_threshold_selection_fails_when_no_candidate_satisfies_hard_constraints() -> None:
    impossible = [
        {
            "condition_id": "preserve",
            "control_role": "PRESERVING_CONTROL",
            "expected_decision": "PRESERVE",
            "PS_v1": 0.2,
        },
        {
            "condition_id": "reject",
            "control_role": "DESTRUCTIVE_CONTROL",
            "expected_decision": "REJECT",
            "PS_v1": 0.8,
        },
        {
            "condition_id": "no_geometry",
            "control_role": "NO_GEOMETRY_CONTROL",
            "expected_decision": "REJECT",
            "PS_v1": 0.7,
        },
        {
            "condition_id": "ool",
            "control_role": "OUT_OF_LIBRARY",
            "expected_decision": "ABSTAIN",
            "PS_v1": 0.99,
        },
    ]

    with pytest.raises(ValueError, match="no candidate threshold"):
        select_calibration_threshold(impossible)


def test_observer_fails_closed_on_point_id_and_distance_matrix_ambiguity() -> None:
    protocol, _, _, analysis = _inputs()
    bundle = generate_condition_bundle(
        protocol,
        split_role="CALIBRATION",
        condition_id="no_geometry_control",
        latent_index=1,
    )
    adapter = observer_adapter_input(bundle)
    axis_count = len(bundle["scoring_target"]["expected_pairwise_distances"])
    digits = analysis["observer_and_metric_policy"]["observed_distance_round_digits"]

    output = _observer_output(
        adapter,
        expected_axis_count=axis_count,
        distance_round_digits=digits,
    )
    assert len(output["pair_ids"]) == 91

    duplicate = deepcopy(adapter)
    duplicate["observed_frame"]["point_ids"][1] = duplicate["observed_frame"][
        "point_ids"
    ][0]
    with pytest.raises(ValueError, match="duplicate point_id"):
        _observer_output(
            duplicate,
            expected_axis_count=axis_count,
            distance_round_digits=digits,
        )

    asymmetric = deepcopy(adapter)
    asymmetric["observed_frame"]["pairwise_distances"][0][1] += 0.01
    with pytest.raises(ValueError, match="exactly symmetric"):
        _observer_output(
            asymmetric,
            expected_axis_count=axis_count,
            distance_round_digits=digits,
        )


def test_lock_validation_rejects_tampering_raw_payloads_and_upstream_drift() -> None:
    protocol, formal, generator, analysis = _inputs()
    lock = _lock()
    assert validate_known_geometry_calibration_lock(
        lock,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
    )["valid"] is True

    tampered = deepcopy(lock)
    tampered["selected_PS_v1_threshold"] = 0.5
    result = validate_known_geometry_calibration_lock(
        tampered,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
    )
    assert result["valid"] is False
    assert "calibration_lock_does_not_match_deterministic_recomputation" in result["errors"]

    leaked = deepcopy(lock)
    leaked["coordinates_2d"] = [[0.0, 0.0]]
    result = validate_known_geometry_calibration_lock(
        leaked,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
    )
    assert result["valid"] is False
    assert "calibration_lock_contains_raw_payload_fields" in result["errors"]

    drifted_analysis = deepcopy(analysis)
    drifted_analysis["decision_rule"]["equality_decision"] = "REJECT"
    result = validate_known_geometry_calibration_lock(
        lock,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=drifted_analysis,
    )
    assert result["valid"] is False
    assert any(error.startswith("calibration_recomputation_error") for error in result["errors"])


def test_package_writer_and_validator_enforce_exact_outside_git_package(
    tmp_path: Path,
) -> None:
    protocol, formal, generator, analysis = _inputs()
    report_dir = tmp_path / "calibration-lock"
    paths = write_known_geometry_calibration_lock_package(
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        output_dir=report_dir,
        repo_root=REPO_ROOT,
    )

    assert {path.name for path in report_dir.iterdir()} == EXPECTED_PACKAGE_FILES
    assert Path(paths["lock"]).name == LOCK_FILENAME
    assert Path(paths["manifest"]).name == MANIFEST_FILENAME
    validation = validate_known_geometry_calibration_lock_package(
        report_dir,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
    )
    assert validation["valid"] is True

    (report_dir / "unexpected.txt").write_text("unexpected\n")
    validation = validate_known_geometry_calibration_lock_package(
        report_dir,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
    )
    assert validation["valid"] is False
    assert "package_file_set_mismatch" in validation["errors"]


def test_package_validator_detects_lock_and_manifest_tampering(tmp_path: Path) -> None:
    protocol, formal, generator, analysis = _inputs()
    report_dir = tmp_path / "calibration-lock"
    write_known_geometry_calibration_lock_package(
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
        output_dir=report_dir,
        repo_root=REPO_ROOT,
    )
    lock_path = report_dir / LOCK_FILENAME
    payload = load_json_object(lock_path)
    payload["metric_lock"]["selected_PS_v1_threshold"] = 0.0
    lock_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    validation = validate_known_geometry_calibration_lock_package(
        report_dir,
        protocol=protocol,
        formal_metric_protocol=formal,
        generator_validation=generator,
        analysis_spec=analysis,
    )
    assert validation["valid"] is False
    assert any(error.startswith("lock:") for error in validation["errors"])
    assert "package_manifest_does_not_match_lock" in validation["errors"]


def test_package_writer_rejects_repo_nonempty_and_symlink_targets(tmp_path: Path) -> None:
    protocol, formal, generator, analysis = _inputs()
    kwargs = {
        "protocol": protocol,
        "formal_metric_protocol": formal,
        "generator_validation": generator,
        "analysis_spec": analysis,
        "repo_root": REPO_ROOT,
    }
    with pytest.raises(RuntimeError, match="refuse to write"):
        write_known_geometry_calibration_lock_package(
            **kwargs,
            output_dir=REPO_ROOT / "forbidden-calibration-lock",
        )

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("keep\n")
    with pytest.raises(ValueError, match="absent or empty"):
        write_known_geometry_calibration_lock_package(**kwargs, output_dir=nonempty)

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    symlink_dir = tmp_path / "linked"
    symlink_dir.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="must not be a symlink"):
        write_known_geometry_calibration_lock_package(**kwargs, output_dir=symlink_dir)


def test_build_and_validate_clis_emit_valid_structured_results(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_dir = tmp_path / "calibration-lock"
    main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--output-dir",
            str(report_dir),
        ]
    )
    build_output = capsys.readouterr().out
    assert '"valid": true' in build_output
    assert str(report_dir) in build_output

    validate_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--report-dir",
            str(report_dir),
        ]
    )
    validate_output = capsys.readouterr().out
    assert '"valid": true' in validate_output
    assert '"primary_evaluation_executed": false' in validate_output

    validate_main(["--repo-root", str(REPO_ROOT)])
    in_memory_output = capsys.readouterr().out
    assert '"valid": true' in in_memory_output
    assert '"selected_PS_v1_threshold": 0.956320231636' in in_memory_output
