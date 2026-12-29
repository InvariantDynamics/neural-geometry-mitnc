from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_v2_development_plan import (
    CHECK_ROLE,
    DEVELOPMENT_PLAN_CLAIM_CLASSIFICATION,
    DEVELOPMENT_PLAN_EVIDENCE_CLASS,
    DEVELOPMENT_PLAN_SCHEMA_VERSION,
    EXPECTED_PACKAGE_FILES,
    FIT_ROLE,
    FIT_SCALE_ROLE,
    FIT_THRESHOLD_ROLE,
    MANIFEST_FILENAME,
    PROHIBITED_PLAN_RESULT_OR_PAYLOAD_FIELDS,
    REPORT_FILENAME,
    build_known_geometry_v2_development_plan,
    main,
    validate_known_geometry_v2_development_plan,
    validate_known_geometry_v2_development_plan_package,
    validate_main,
    write_known_geometry_v2_development_plan_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
V1_PROTOCOL_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)
V1_ANALYSIS_SPEC_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json"
)
V2_REDESIGN_SPEC_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json"
)


def _inputs() -> tuple[dict, dict, dict]:
    return (
        load_json_object(V2_REDESIGN_SPEC_PATH),
        load_json_object(V1_PROTOCOL_PATH),
        load_json_object(V1_ANALYSIS_SPEC_PATH),
    )


def _plan() -> dict:
    redesign, protocol, analysis = _inputs()
    return build_known_geometry_v2_development_plan(
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
    )


def _validate(payload: dict) -> dict:
    redesign, protocol, analysis = _inputs()
    return validate_known_geometry_v2_development_plan(
        payload,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
    )


def _field_names(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*(_field_names(child) for child in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_field_names(child) for child in value), set())
    return set()


def _write_package(output_dir: Path) -> dict[str, str]:
    redesign, protocol, analysis = _inputs()
    return write_known_geometry_v2_development_plan_package(
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )


def _validate_package(report_dir: Path) -> dict:
    redesign, protocol, analysis = _inputs()
    return validate_known_geometry_v2_development_plan_package(
        report_dir,
        repo_root=REPO_ROOT,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
    )


def test_development_plan_is_deterministic_plan_only_contract() -> None:
    first = _plan()
    repeated = _plan()
    validation = _validate(first)

    assert first == repeated
    assert first["schema_version"] == DEVELOPMENT_PLAN_SCHEMA_VERSION
    assert first["evidence_class"] == DEVELOPMENT_PLAN_EVIDENCE_CLASS
    assert first["claim_classification"] == DEVELOPMENT_PLAN_CLAIM_CLASSIFICATION
    assert canonical_json_sha256(first) == validation["actual_development_plan_sha256"]
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["development_execution_plan_ready"] is True
    assert validation["development_execution_authorized"] is False
    assert validation["development_payloads_generated"] is False
    assert validation["v1_primary_payloads_read"] is False


def test_development_plan_freezes_fit_subroles_check_split_and_seed_isolation() -> None:
    plan = _plan()
    split = plan["development_population"]["internal_split"]
    fit = split["fit"]
    fit_scale, fit_threshold = split["fit_subroles"]
    check = split["check"]

    assert fit["role"] == FIT_ROLE
    assert fit["cluster_indices"] == list(range(0, 8))
    assert fit_scale["role"] == FIT_SCALE_ROLE
    assert fit_scale["cluster_indices"] == list(range(0, 4))
    assert fit_threshold["role"] == FIT_THRESHOLD_ROLE
    assert fit_threshold["cluster_indices"] == list(range(4, 8))
    assert check["role"] == CHECK_ROLE
    assert check["cluster_indices"] == list(range(8, 16))

    fit_seeds = {
        seed for values in fit["seed_namespaces"].values() for seed in values
    }
    check_seeds = {
        seed for values in check["seed_namespaces"].values() for seed in values
    }
    assert fit_seeds.isdisjoint(check_seeds)
    assert split["check_feedback_into_candidate_fit"] == "forbidden"


def test_development_plan_freezes_exact_nuisance_matrix_and_workload() -> None:
    plan = _plan()
    cells = plan["nuisance_matrix"]["cells"]
    totals = plan["workload_totals"]

    assert len(cells) == 12
    assert [cell["pair_observation_count_per_case"] for cell in cells[:3]] == [
        120,
        91,
        66,
    ]
    assert all(cell["case_count"] == 96 for cell in cells)
    assert all(cell["fit_case_count"] == 48 for cell in cells)
    assert all(cell["check_case_count"] == 48 for cell in cells)
    assert totals == {
        "case_count": 1152,
        "fit_case_count": 576,
        "check_case_count": 576,
        "pair_observation_count": 106368,
        "fit_pair_observation_count": 53184,
        "check_pair_observation_count": 53184,
        "scale_fit_case_count": 96,
        "threshold_fit_case_count": 240,
        "check_threshold_eligible_case_count": 480,
    }


def test_development_plan_freezes_one_global_candidate_and_check_only_gate() -> None:
    plan = _plan()
    analysis = plan["analysis_plan"]

    assert analysis["scale_fit"]["scope"] == (
        "one_global_scale_across_all_fit_cells_and_pilot_families"
    )
    assert analysis["threshold_fit"]["scope"] == (
        "one_global_threshold_across_all_fit_cells_and_conditions"
    )
    assert analysis["threshold_fit"]["condition_or_family_specific_thresholds"] == (
        "forbidden"
    )
    assert analysis["check_gate"]["candidate_refit"] == "forbidden"
    assert analysis["check_gate"]["required_exact_decisions_in_every_nuisance_cell"]
    assert analysis["check_gate"]["required_primary_endpoint_relation"] == (
        "strictly_greater_than_zero"
    )
    assert analysis["diagnostic_ablation_promotion_eligibility"] == "none"


def test_development_plan_contains_no_result_payload_or_execution_authority() -> None:
    plan = _plan()

    assert PROHIBITED_PLAN_RESULT_OR_PAYLOAD_FIELDS.isdisjoint(_field_names(plan))
    assert plan["development_payloads_generated"] is False
    assert plan["development_measurements_executed"] is False
    assert plan["stage_scope"]["development_execution_authorized"] is False
    assert plan["execution_authorization_gate"][
        "future_runner_requires_explicit_authorization_flag"
    ]
    assert plan["v1_quarantine"]["v1_primary_payloads_read"] is False
    assert plan["execution_authorization_gate"]["prohibited_input_roles"] == [
        "CALIBRATION",
        "PRIMARY_EVALUATION",
        "REPLICATION",
    ]


def test_development_plan_rejects_split_workload_or_authority_tampering() -> None:
    plan = _plan()
    tampered = deepcopy(plan)
    tampered["development_population"]["internal_split"]["check"][
        "cluster_indices"
    ] = list(range(7, 15))
    tampered["workload_totals"]["case_count"] = 1151
    tampered["stage_scope"]["development_execution_authorized"] = True

    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "development_check_cluster_indices_mismatch" in validation["errors"]
    assert "development_workload_totals_mismatch" in validation["errors"]
    assert "stage2f1_must_remain_plan_only_and_execution_blocked" in validation["errors"]
    assert "development_plan_does_not_match_frozen_builder" in validation["errors"]


def test_development_plan_package_is_exact_outside_git_and_valid(tmp_path: Path) -> None:
    output_dir = tmp_path / "stage2f1-plan"
    paths = _write_package(output_dir)
    validation = _validate_package(output_dir)

    assert set(path.name for path in output_dir.iterdir()) == EXPECTED_PACKAGE_FILES
    assert paths["report_dir"] == str(output_dir.resolve())
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["development_execution_plan_ready"] is True
    assert validation["development_execution_authorized"] is False
    assert validation["development_payloads_generated"] is False

    manifest = load_json_object(output_dir / MANIFEST_FILENAME)
    plan = load_json_object(output_dir / REPORT_FILENAME)
    assert manifest["development_plan_canonical_sha256"] == canonical_json_sha256(plan)
    assert manifest["exact_file_set"] == sorted(EXPECTED_PACKAGE_FILES)


def test_development_plan_writer_rejects_repo_path_and_package_rejects_tampering(
    tmp_path: Path,
) -> None:
    with pytest.raises(RuntimeError, match="inside repo"):
        _write_package(REPO_ROOT / "generated-stage2f1-plan")

    output_dir = tmp_path / "tampered-stage2f1-plan"
    _write_package(output_dir)
    plan_path = output_dir / REPORT_FILENAME
    plan = load_json_object(plan_path)
    plan["workload_totals"]["pair_observation_count"] = 1
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    validation = _validate_package(output_dir)

    assert validation["valid"] is False
    assert "plan:development_workload_totals_mismatch" in validation["errors"]
    assert "package_manifest_does_not_match_plan" in validation["errors"]


def test_development_plan_clis_build_and_validate_without_execution(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "cli-stage2f1-plan"
    main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--output-dir",
            str(output_dir),
        ]
    )
    build_output = capsys.readouterr().out
    assert '"valid": true' in build_output
    assert '"development_payloads_generated": false' in build_output
    assert '"development_execution_authorized": false' in build_output

    validate_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--report-dir",
            str(output_dir),
        ]
    )
    package_output = capsys.readouterr().out
    assert '"valid": true' in package_output
    assert '"development_measurements_executed": false' in package_output
    assert '"v1_primary_payloads_read": false' in package_output

    validate_main(["--repo-root", str(REPO_ROOT)])
    memory_output = capsys.readouterr().out
    assert '"valid": true' in memory_output
    assert '"development_execution_plan_ready": true' in memory_output
    assert '"execution_requires_explicit_authorization": true' in memory_output
