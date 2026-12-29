from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_v2_development_plan import (
    AUTHORIZATION_FLAG,
    PLAN_FILENAME,
    build_stage2g_v2_development_plan,
    main,
    validate_main,
    validate_stage2g_v2_development_plan,
    validate_stage2g_v2_development_plan_package,
    write_stage2g_v2_development_plan_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
REDESIGN_PATH = REPO_ROOT / "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json"
GENERATOR_PATH = REPO_ROOT / "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json"
ANALYSIS_PATH = REPO_ROOT / "protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json"


def _inputs() -> tuple[dict, dict, dict]:
    return (
        load_json_object(REDESIGN_PATH),
        load_json_object(GENERATOR_PATH),
        load_json_object(ANALYSIS_PATH),
    )


def _plan() -> dict:
    redesign, generator, analysis = _inputs()
    return build_stage2g_v2_development_plan(
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
    )


def test_plan_is_deterministic_payload_free_and_valid() -> None:
    redesign, generator, analysis = _inputs()
    first = _plan()
    second = _plan()
    assert canonical_json_sha256(first) == canonical_json_sha256(second)
    validation = validate_stage2g_v2_development_plan(
        first,
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
    )
    assert validation["valid"] is True
    assert validation["development_execution_authorized"] is False
    assert validation["reserved_support_generated"] is False
    assert validation["metric_values_read"] is False


def test_plan_freezes_three_disjoint_internal_subroles() -> None:
    population = _plan()["development_population"]
    assert population["reference_fit"]["cluster_indices"] == list(range(0, 4))
    assert population["candidate_selection"]["cluster_indices"] == list(range(4, 8))
    assert population["check"]["cluster_indices"] == list(range(8, 16))
    seed_sets = [
        {
            seed
            for values in population[name]["seed_namespaces"].values()
            for seed in values
        }
        for name in ("reference_fit", "candidate_selection", "check")
    ]
    assert not seed_sets[0].intersection(seed_sets[1])
    assert not seed_sets[0].intersection(seed_sets[2])
    assert not seed_sets[1].intersection(seed_sets[2])


def test_plan_freezes_exact_workload_and_candidate_grid() -> None:
    plan = _plan()
    workload = plan["workload_contract"]
    assert workload["case_count"] == 4224
    assert workload["reference_fit_case_count"] == 1056
    assert workload["candidate_selection_case_count"] == 1056
    assert workload["check_case_count"] == 2112
    assert workload["nuisance_cell_count"] == 12
    assert plan["candidate_selection_contract"]["candidate_values"] == [
        0.0,
        0.005,
        0.01,
        0.02,
        0.03,
        0.04,
    ]
    assert plan["execution_authorization_gate"]["required_flag"] == AUTHORIZATION_FLAG


def test_plan_declares_development_values_nonportable_and_check_no_refit() -> None:
    plan = _plan()
    assert "discarded_after_this_gate" in plan["provisional_parameter_contract"][
        "portability"
    ]
    assert plan["fixed_candidate_check_contract"]["refit"] == "forbidden"
    assert plan["candidate_selection_contract"]["no_passing_candidate"] == (
        "stop_and_preserve_failure_without_check_access"
    )
    assert plan["stage_scope"]["development_execution_authorized"] is False
    assert plan["stage_scope"]["model_inference_authorized"] is False


def test_plan_validator_rejects_authority_workload_and_seed_tampering() -> None:
    redesign, generator, analysis = _inputs()
    for mutate in (
        lambda value: value["stage_scope"].__setitem__(
            "development_execution_authorized", True
        ),
        lambda value: value["workload_contract"].__setitem__("case_count", 4223),
        lambda value: value["development_population"]["check"]["seed_namespaces"][
            "latent_generation"
        ].__setitem__(0, 51001),
    ):
        tampered = deepcopy(_plan())
        mutate(tampered)
        validation = validate_stage2g_v2_development_plan(
            tampered,
            redesign_spec=redesign,
            generator_spec=generator,
            analysis_spec=analysis,
        )
        assert validation["valid"] is False


def test_plan_package_is_exact_outside_git_and_tamper_evident(tmp_path: Path) -> None:
    redesign, generator, analysis = _inputs()
    output_dir = tmp_path / "plan"
    paths = write_stage2g_v2_development_plan_package(
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )
    assert {path.name for path in output_dir.iterdir()} == {
        PLAN_FILENAME,
        "report_package_manifest.json",
    }
    validation = validate_stage2g_v2_development_plan_package(
        Path(paths["report_dir"]),
        repo_root=REPO_ROOT,
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
    )
    assert validation["valid"] is True
    (output_dir / "unexpected.txt").write_text("not allowed", encoding="utf-8")
    assert validate_stage2g_v2_development_plan_package(
        output_dir,
        repo_root=REPO_ROOT,
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
    )["valid"] is False


def test_plan_writer_rejects_repo_output_path() -> None:
    redesign, generator, analysis = _inputs()
    with pytest.raises(RuntimeError):
        write_stage2g_v2_development_plan_package(
            redesign_spec=redesign,
            generator_spec=generator,
            analysis_spec=analysis,
            output_dir=REPO_ROOT / ".forbidden-stage2g-v2-plan",
            repo_root=REPO_ROOT,
        )


def test_plan_clis_build_and_validate_without_execution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_dir = tmp_path / "plan-cli"
    main(["--repo-root", str(REPO_ROOT), "--output-dir", str(output_dir)])
    assert '"valid": true' in capsys.readouterr().out
    validate_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--report-dir",
            str(output_dir),
        ]
    )
    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"reserved_support_generated": false' in output
