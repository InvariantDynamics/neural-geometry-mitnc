from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_v3_analysis_spec import (
    V3_ANALYSIS_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_development_plan import (
    AUTHORIZATION_FLAG,
    DEVELOPMENT_ROLE,
    EXPECTED_PACKAGE_FILES,
    PLAN_FILENAME,
    build_stage2g_v3_development_plan,
    main,
    validate_main,
    validate_stage2g_v3_development_plan,
    validate_stage2g_v3_development_plan_package,
    write_stage2g_v3_development_plan_package,
)
from neural_geometry.known_geometry_stage2g_v3_generator import (
    V3_GENERATOR_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    CONTRACT_PATH,
    ELIGIBLE_OOD_FEATURE_IDS,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, dict]:
    return (
        load_json_object(REPO_ROOT / CONTRACT_PATH),
        load_json_object(REPO_ROOT / V3_GENERATOR_SPEC_PATH),
        load_json_object(REPO_ROOT / V3_ANALYSIS_SPEC_PATH),
    )


def _plan() -> dict:
    successor, generator, analysis = _inputs()
    return build_stage2g_v3_development_plan(
        successor_contract=successor,
        generator_spec=generator,
        analysis_spec=analysis,
    )


def _validate(payload: dict, *, analysis: dict | None = None) -> dict:
    successor, generator, canonical_analysis = _inputs()
    return validate_stage2g_v3_development_plan(
        payload,
        successor_contract=successor,
        generator_spec=generator,
        analysis_spec=analysis or canonical_analysis,
    )


def test_v3_development_plan_is_deterministic_and_payload_free() -> None:
    first = _plan()
    second = _plan()
    validation = _validate(first)

    assert first == second
    assert canonical_json_sha256(first) == (
        "b23c0107bc60f3fc2a7bca54e68b4f5f5f9cab686a3b3756141b60f6a8177b19"
    )
    assert first["development_plan_id"] == (
        "known_geometry_stage2g_v3_development_execution_plan_v1_3626a9064e849a780edc"
    )
    assert validation["valid"] is True
    assert validation["development_execution_authorized"] is False
    assert validation["reserved_support_generated"] is False


def test_v3_development_plan_freezes_subroles_workload_and_OOD_space() -> None:
    plan = _plan()
    population = plan["development_population"]
    workload = plan["workload_contract"]
    ood = plan["provisional_parameter_contract"]["OOD_reference"]

    assert population["reserved_role"] == DEVELOPMENT_ROLE
    assert population["reference_fit"]["cluster_indices"] == list(range(0, 4))
    assert population["candidate_selection"]["cluster_indices"] == list(
        range(4, 8)
    )
    assert population["check"]["cluster_indices"] == list(range(8, 16))
    seed_sets = [
        {
            seed
            for values in population[name]["seed_namespaces"].values()
            for seed in values
        }
        for name in ("reference_fit", "candidate_selection", "check")
    ]
    assert all(
        not left.intersection(right)
        for index, left in enumerate(seed_sets)
        for right in seed_sets[index + 1 :]
    )
    assert workload["case_count"] == 4224
    assert workload["reference_fit_case_count"] == 1056
    assert workload["candidate_selection_case_count"] == 1056
    assert workload["check_case_count"] == 2112
    assert ood["feature_ids"] == list(ELIGIBLE_OOD_FEATURE_IDS)
    assert ood["zero_MAD"] == "fail_closed"
    assert ood["numeric_epsilon_or_floor"] == "forbidden"
    assert ood["post_support_feature_exclusion"] == "forbidden"


def test_v3_development_plan_freezes_authorization_and_output_boundaries() -> None:
    plan = _plan()
    scope = plan["stage_scope"]
    gate = plan["execution_authorization_gate"]

    assert scope["plan_only"] is True
    assert scope["plan_package_write_authorized"] is True
    assert scope["development_execution_authorized"] is False
    assert scope["reserved_support_generation_authorized"] is False
    assert gate["required_flag"] == AUTHORIZATION_FLAG
    assert gate["authorized_input_role"] == DEVELOPMENT_ROLE
    assert gate["all_other_reserved_roles"] == "forbidden"
    assert plan["aggregate_output_contract"]["exact_file_set"] == sorted(
        {"stage2g_v3_development_summary.json", "report_package_manifest.json"}
    )


def test_v3_development_plan_rejects_feature_authority_and_upstream_tampering() -> None:
    plan = _plan()
    tampered = deepcopy(plan)
    tampered["provisional_parameter_contract"]["OOD_reference"][
        "numeric_epsilon_or_floor"
    ] = 1e-12
    tampered["stage_scope"]["development_execution_authorized"] = True
    tampered["selected_OOD_cutoff"] = 2.0
    validation = _validate(tampered)

    _, _, analysis = _inputs()
    drifted_analysis = deepcopy(analysis)
    drifted_analysis["development_candidate_contract"]["objective_order"] = []
    upstream_validation = _validate(plan, analysis=drifted_analysis)

    assert validation["valid"] is False
    assert "development_plan_contains_result_payload_or_selected_parameter" in (
        validation["errors"]
    )
    assert "development_plan_execution_boundary_mismatch" in validation["errors"]
    assert "development_OOD_reference_contract_mismatch" in validation["errors"]
    assert upstream_validation["valid"] is False
    assert "upstream_or_builder_error:ValueError" in upstream_validation["errors"]


def test_v3_development_plan_package_round_trip_is_outside_git(
    tmp_path: Path,
) -> None:
    successor, generator, analysis = _inputs()
    output_dir = tmp_path / "v3-plan"

    paths = write_stage2g_v3_development_plan_package(
        successor_contract=successor,
        generator_spec=generator,
        analysis_spec=analysis,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )
    validation = validate_stage2g_v3_development_plan_package(
        Path(paths["report_dir"]),
        repo_root=REPO_ROOT,
        successor_contract=successor,
        generator_spec=generator,
        analysis_spec=analysis,
    )

    assert set(path.name for path in output_dir.iterdir()) == EXPECTED_PACKAGE_FILES
    assert load_json_object(output_dir / PLAN_FILENAME) == _plan()
    assert validation["valid"] is True
    assert validation["development_execution_authorized"] is False


def test_v3_development_plan_refuses_repo_output() -> None:
    successor, generator, analysis = _inputs()
    with pytest.raises(RuntimeError, match="inside repo"):
        write_stage2g_v3_development_plan_package(
            successor_contract=successor,
            generator_spec=generator,
            analysis_spec=analysis,
            output_dir=REPO_ROOT / "forbidden-v3-plan",
            repo_root=REPO_ROOT,
        )


def test_v3_development_plan_validation_cli_is_execution_free(
    capsys: pytest.CaptureFixture[str],
) -> None:
    validate_main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"development_execution_authorized": false' in output
    assert '"reserved_support_generated": false' in output


def test_v3_development_plan_build_cli_writes_only_plan_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_dir = tmp_path / "cli-v3-plan"
    main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--output-dir",
            str(output_dir),
        ]
    )

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert set(path.name for path in output_dir.iterdir()) == EXPECTED_PACKAGE_FILES
