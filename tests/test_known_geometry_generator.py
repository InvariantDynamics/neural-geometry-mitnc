from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_generator import (
    EXPECTED_PACKAGE_FILES,
    GENERATOR_VALIDATION_CLAIM_CLASSIFICATION,
    GENERATOR_VALIDATION_SCHEMA_VERSION,
    MANIFEST_FILENAME,
    REPORT_FILENAME,
    build_generator_validation_report,
    generate_condition_bundle,
    main,
    observer_adapter_input,
    validate_generated_bundle,
    validate_generator_validation_package,
    validate_generator_validation_report,
    validate_main,
    write_generator_validation_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)


def _protocol() -> dict:
    return load_json_object(PROTOCOL_PATH)


def test_generator_report_covers_exact_stage2b_matrix_without_raw_payloads() -> None:
    report = build_generator_validation_report(_protocol())

    assert report["schema_version"] == GENERATOR_VALIDATION_SCHEMA_VERSION
    assert report["claim_classification"] == GENERATOR_VALIDATION_CLAIM_CLASSIFICATION
    assert report["passed"] is True
    assert report["generated_instance_count"] == 48
    assert set(report["condition_counts"].values()) == {8}
    assert set(report["split_counts"].values()) == {12}
    assert len(report["semantic_seed_variation_checks"]) == 16
    assert len(report["matched_control_checks"]) == 16
    assert all(check["passed"] for check in report["semantic_seed_variation_checks"])
    assert all(check["passed"] for check in report["matched_control_checks"])
    assert report["raw_payloads_persisted"] is False
    assert report["raw_payload_content_rendered"] is False
    assert report["model_inference_used"] is False
    assert report["scientific_claim_ready"] is False
    rendered = json.dumps(report, sort_keys=True)
    assert '"coordinates_2d"' not in rendered
    assert '"pairwise_distances"' not in rendered
    assert '"latent_truth"' not in rendered
    assert '"scoring_target"' not in rendered


def test_same_seed_is_byte_identical_and_different_seed_changes_semantics() -> None:
    protocol = _protocol()
    first = generate_condition_bundle(
        protocol,
        split_role="METRIC_TRAINING",
        condition_id="line_identity",
        latent_index=0,
    )
    repeated = generate_condition_bundle(
        protocol,
        split_role="METRIC_TRAINING",
        condition_id="line_identity",
        latent_index=0,
    )
    different_seed = generate_condition_bundle(
        protocol,
        split_role="METRIC_TRAINING",
        condition_id="line_identity",
        latent_index=1,
    )

    assert canonical_json_sha256(first) == canonical_json_sha256(repeated)
    assert first == repeated
    assert first["latent_truth"]["coordinates_2d"] != different_seed["latent_truth"]["coordinates_2d"]
    first_semantics = {
        "coordinates_2d": first["latent_truth"]["coordinates_2d"],
        "expected_pairwise_distances": first["latent_truth"]["expected_pairwise_distances"],
    }
    different_semantics = {
        "coordinates_2d": different_seed["latent_truth"]["coordinates_2d"],
        "expected_pairwise_distances": different_seed["latent_truth"]["expected_pairwise_distances"],
    }
    assert canonical_json_sha256(first_semantics) != canonical_json_sha256(different_semantics)


@pytest.mark.parametrize(
    ("preserving_condition", "destructive_condition"),
    [
        ("line_identity", "line_point_collapse"),
        ("cycle_identity", "cycle_axis_collapse"),
    ],
)
def test_matched_controls_share_latent_and_nuisance_but_change_observation(
    preserving_condition: str, destructive_condition: str
) -> None:
    protocol = _protocol()
    preserving = generate_condition_bundle(
        protocol,
        split_role="PRIMARY_EVALUATION",
        condition_id=preserving_condition,
        latent_index=0,
    )
    destructive = generate_condition_bundle(
        protocol,
        split_role="PRIMARY_EVALUATION",
        condition_id=destructive_condition,
        latent_index=0,
    )

    assert preserving["latent_instance_id"] == destructive["latent_instance_id"]
    assert preserving["latent_truth"] == destructive["latent_truth"]
    assert preserving["nuisance_configuration"] == destructive["nuisance_configuration"]
    assert preserving["seeds"]["observation_noise"] == destructive["seeds"]["observation_noise"]
    assert preserving["seeds"]["missingness"] == destructive["seeds"]["missingness"]
    assert preserving["seeds"]["control_transform"] != destructive["seeds"]["control_transform"]
    assert preserving["observation_transform"] != destructive["observation_transform"]
    assert preserving["observed_frame"] != destructive["observed_frame"]


def test_observer_adapter_receives_only_observed_frame_and_fails_on_target_leakage() -> None:
    protocol = _protocol()
    bundle = generate_condition_bundle(
        protocol,
        split_role="CALIBRATION",
        condition_id="cycle_identity",
        latent_index=0,
    )

    adapter_input = observer_adapter_input(bundle)

    assert set(adapter_input) == {"observed_frame"}
    assert "latent_truth" not in json.dumps(adapter_input)
    assert "scoring_target" not in json.dumps(adapter_input)
    assert validate_generated_bundle(bundle, protocol=protocol) == []

    leaked = deepcopy(bundle)
    leaked["observed_frame"]["target_topology"] = "cycle"
    with pytest.raises(ValueError, match="target or provenance"):
        observer_adapter_input(leaked)
    assert "observed_frame_contains_target_or_provenance_fields" in validate_generated_bundle(
        leaked, protocol=protocol
    )


def test_generated_bundle_validator_fails_closed_on_nonfinite_or_unknown_scope() -> None:
    protocol = _protocol()
    bundle = generate_condition_bundle(
        protocol,
        split_role="REPLICATION",
        condition_id="stratified_out_of_recognition_library",
        latent_index=1,
    )
    bundle["observed_frame"]["coordinates_2d"][0][0] = float("nan")

    assert "generated_bundle_contains_nonfinite_value" in validate_generated_bundle(bundle, protocol=protocol)
    with pytest.raises(ValueError, match="unknown split_role"):
        generate_condition_bundle(
            protocol,
            split_role="LEAKED_EVALUATION",
            condition_id="line_identity",
            latent_index=0,
        )
    with pytest.raises(ValueError, match="latent_index"):
        generate_condition_bundle(
            protocol,
            split_role="METRIC_TRAINING",
            condition_id="line_identity",
            latent_index=2,
        )


def test_report_validation_rejects_tampering_and_protocol_drift() -> None:
    protocol = _protocol()
    report = build_generator_validation_report(protocol)
    assert validate_generator_validation_report(report, protocol=protocol)["valid"] is True

    tampered = deepcopy(report)
    tampered["instance_records"][0]["latent_semantics_sha256"] = "0" * 64
    validation = validate_generator_validation_report(tampered, protocol=protocol)
    assert validation["valid"] is False
    assert "generator_validation_report_does_not_match_deterministic_regeneration" in validation["errors"]

    raw_leak = deepcopy(report)
    raw_leak["points"] = [[0.0, 0.0]]
    validation = validate_generator_validation_report(raw_leak, protocol=protocol)
    assert validation["valid"] is False
    assert "generator_validation_report_contains_raw_payload_fields" in validation["errors"]

    drifted_protocol = deepcopy(protocol)
    drifted_protocol["family_scope"]["pilot_families"].append("stochastic_tree")
    with pytest.raises(ValueError, match="frozen known-geometry protocol digest"):
        build_generator_validation_report(drifted_protocol)


def test_package_writer_and_validator_enforce_exact_outside_git_artifact(tmp_path: Path) -> None:
    report_dir = tmp_path / "generator-package"
    paths = write_generator_validation_package(
        protocol=_protocol(),
        output_dir=report_dir,
        repo_root=REPO_ROOT,
    )

    assert set(path.name for path in report_dir.iterdir()) == EXPECTED_PACKAGE_FILES
    assert Path(paths["report"]).name == REPORT_FILENAME
    assert Path(paths["manifest"]).name == MANIFEST_FILENAME
    validation = validate_generator_validation_package(report_dir, protocol=_protocol())
    assert validation["valid"] is True
    assert validation["generator_validation_canonical_sha256"]

    manifest = load_json_object(report_dir / MANIFEST_FILENAME)
    assert manifest["raw_payloads_persisted"] is False
    assert manifest["scientific_claim_ready"] is False


def test_package_validator_rejects_report_tampering_and_extra_files(tmp_path: Path) -> None:
    report_dir = tmp_path / "generator-package"
    write_generator_validation_package(
        protocol=_protocol(),
        output_dir=report_dir,
        repo_root=REPO_ROOT,
    )
    report_path = report_dir / REPORT_FILENAME
    report = load_json_object(report_path)
    report["passed"] = False
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    validation = validate_generator_validation_package(report_dir, protocol=_protocol())
    assert validation["valid"] is False
    assert any(error.startswith("report:") for error in validation["errors"])
    assert "package_manifest_does_not_match_report" in validation["errors"]

    (report_dir / "unexpected.json").write_text("{}\n")
    validation = validate_generator_validation_package(report_dir, protocol=_protocol())
    assert validation["valid"] is False
    assert "package_file_set_mismatch" in validation["errors"]


def test_package_writer_rejects_inside_git_and_nonempty_destinations(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="inside repo"):
        write_generator_validation_package(
            protocol=_protocol(),
            output_dir=REPO_ROOT / "should-not-exist-stage2b-output",
            repo_root=REPO_ROOT,
        )

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "existing.txt").write_text("preserve me\n")
    with pytest.raises(ValueError, match="absent or empty"):
        write_generator_validation_package(
            protocol=_protocol(),
            output_dir=nonempty,
            repo_root=REPO_ROOT,
        )
    assert (nonempty / "existing.txt").read_text() == "preserve me\n"


def test_package_validator_rejects_symlinked_package_member(tmp_path: Path) -> None:
    report_dir = tmp_path / "generator-package"
    write_generator_validation_package(
        protocol=_protocol(),
        output_dir=report_dir,
        repo_root=REPO_ROOT,
    )
    manifest_path = report_dir / MANIFEST_FILENAME
    manifest_path.unlink()
    manifest_path.symlink_to(report_dir / REPORT_FILENAME)

    validation = validate_generator_validation_package(report_dir, protocol=_protocol())
    assert validation["valid"] is False
    assert "package_contains_symlink" in validation["errors"]


def test_generator_cli_writes_and_validates_package(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report_dir = tmp_path / "generator-package"
    main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--output-dir",
            str(report_dir),
        ]
    )
    validate_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--report-dir",
            str(report_dir),
        ]
    )
    validate_main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (report_dir / REPORT_FILENAME).is_file()
    assert (report_dir / MANIFEST_FILENAME).is_file()


def test_generator_cli_fails_closed_for_nonempty_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report_dir = tmp_path / "generator-package"
    report_dir.mkdir()
    (report_dir / "existing.txt").write_text("preserve me\n")

    with pytest.raises(SystemExit):
        main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--output-dir",
                str(report_dir),
            ]
        )

    output = capsys.readouterr().out
    assert '"valid": false' in output
    assert (report_dir / "existing.txt").read_text() == "preserve me\n"
