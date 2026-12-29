from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object
from neural_geometry.known_geometry_stage2g_preregistration import (
    FORMAL_METRIC_PROTOCOL_PATH,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_analysis_spec import (
    V3_ANALYSIS_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_development_plan import (
    AUTHORIZATION_FLAG,
    build_stage2g_v3_development_plan,
    write_stage2g_v3_development_plan_package,
)
from neural_geometry.known_geometry_stage2g_v3_development_runner import (
    RUNNER_CONFIGURATION,
    _fit_ood_reference,
    _operational_failure_summary,
    build_runner_preflight,
    execute_development,
    main,
    validate_development_summary,
    validate_main,
)
from neural_geometry.known_geometry_stage2g_v3_generator import (
    V3_GENERATOR_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    CONTRACT_PATH,
    ELIGIBLE_OOD_FEATURE_IDS,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, dict, dict, dict]:
    return (
        load_json_object(REPO_ROOT / CONTRACT_PATH),
        load_json_object(REPO_ROOT / STAGE2G_V2_REDESIGN_SPEC_PATH),
        load_json_object(REPO_ROOT / V3_GENERATOR_SPEC_PATH),
        load_json_object(REPO_ROOT / V3_ANALYSIS_SPEC_PATH),
        load_json_object(REPO_ROOT / FORMAL_METRIC_PROTOCOL_PATH),
    )


def _plan() -> dict:
    successor, _, generator, analysis, _ = _inputs()
    return build_stage2g_v3_development_plan(
        successor_contract=successor,
        generator_spec=generator,
        analysis_spec=analysis,
    )


def _preflight(plan: dict | None = None) -> dict:
    successor, redesign, generator, analysis, formal = _inputs()
    return build_runner_preflight(
        plan=plan or _plan(),
        plan_dir=None,
        repo_root=REPO_ROOT,
        successor_contract=successor,
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
        formal_metric_protocol=formal,
    )


def test_v3_runner_preflight_is_ready_and_payload_free() -> None:
    preflight = _preflight()

    assert preflight["valid"] is True
    assert preflight["development_runner_ready"] is True
    assert preflight["runner_configuration_canonical_sha256"] == (
        "84e0fda35db9055e8e6526674e41dec9948a5be3a77f43741794d0c1a440f517"
    )
    assert preflight["eligible_OOD_feature_ids"] == list(
        ELIGIBLE_OOD_FEATURE_IDS
    )
    assert preflight["required_authorization_flag"] == AUTHORIZATION_FLAG
    assert preflight["development_execution_authorized"] is False
    assert preflight["reserved_bundle_builder_invoked"] is False
    assert preflight["reserved_support_generated"] is False
    assert preflight["metric_values_read"] is False
    assert preflight["check_support_read"] is False
    assert preflight["model_inference_used"] is False


def test_v3_runner_preflight_rejects_OOD_and_authorization_drift() -> None:
    plan = _plan()
    tampered = deepcopy(plan)
    tampered["provisional_parameter_contract"]["OOD_reference"][
        "feature_ids"
    ].append("distance_q50")
    tampered["execution_authorization_gate"]["required_flag"] = "--unsafe"

    preflight = _preflight(tampered)

    assert preflight["valid"] is False
    assert any(error.startswith("plan:") for error in preflight["errors"])
    assert "runner_OOD_feature_binding_mismatch" in preflight["errors"]
    assert "runner_authorization_flag_mismatch" in preflight["errors"]


def test_v3_runner_missing_authorization_stops_before_reserved_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    successor, redesign, generator, analysis, formal = _inputs()

    def forbidden(*args: object, **kwargs: object) -> list[dict]:
        raise AssertionError("reserved generation must not be reached")

    monkeypatch.setattr(
        "neural_geometry.known_geometry_stage2g_v3_development_runner._generate_subrole_bundles",
        forbidden,
    )
    with pytest.raises(ValueError, match="explicit execution authorization"):
        execute_development(
            plan=_plan(),
            repo_root=REPO_ROOT,
            successor_contract=successor,
            redesign_spec=redesign,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
            authorize_stage2g_v3_development_execution=False,
        )


def test_v3_runner_uses_exact_nine_feature_reference_without_floor() -> None:
    rows = []
    for offset in (0.0, 1.0, 3.0):
        rows.append(
            {
                "family_id": "stochastic_line",
                "case_digest": f"case-{offset}",
                "observer_features": {
                    feature_id: float(index) + offset
                    for index, feature_id in enumerate(ELIGIBLE_OOD_FEATURE_IDS)
                },
            }
        )

    reference = _fit_ood_reference(rows)

    assert reference["feature_ids"] == list(ELIGIBLE_OOD_FEATURE_IDS)
    assert reference["support_count"] == 3
    assert all(scale > 0.0 for scale in reference["scales"].values())
    constant = deepcopy(rows)
    for row in constant:
        row["observer_features"] = {
            feature_id: 1.0 for feature_id in ELIGIBLE_OOD_FEATURE_IDS
        }
    with pytest.raises(ValueError, match="nonpositive MAD"):
        _fit_ood_reference(constant)


def test_v3_operational_failure_schema_is_aggregate_only_and_valid() -> None:
    plan = _plan()
    summary = _operational_failure_summary(
        plan=plan,
        failure_code="ValueError",
        failure_stage="candidate_scoring_and_ood_reference_fit",
    )
    validation = validate_development_summary(summary, plan=plan)

    assert validation["valid"] is True
    assert summary["outcome_status"] == "FAIL_OPERATIONAL"
    assert summary["frozen_OOD_feature_ids"] == list(ELIGIBLE_OOD_FEATURE_IDS)
    assert summary["candidate_summaries"] == []
    assert summary["raw_payloads_persisted"] is False
    assert summary["retry_under_same_contract_authorized"] is False


def test_v3_summary_validator_rejects_feature_payload_and_retry_tampering() -> None:
    plan = _plan()
    summary = _operational_failure_summary(
        plan=plan,
        failure_code="ValueError",
        failure_stage="runner_preflight",
    )
    summary["frozen_OOD_feature_ids"].append("distance_q50")
    summary["retry_under_same_contract_authorized"] = True
    summary["observer_frame"] = {}

    validation = validate_development_summary(summary, plan=plan)

    assert validation["valid"] is False
    assert "development_OOD_feature_contract_mismatch" in validation["errors"]
    assert "development_boundary_flag_mismatch:retry_under_same_contract_authorized" in (
        validation["errors"]
    )
    assert "development_summary_contains_raw_or_per_case_fields" in validation["errors"]


def test_v3_runner_validation_cli_does_not_generate_support(
    capsys: pytest.CaptureFixture[str],
) -> None:
    validate_main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"reserved_bundle_builder_invoked": false' in output
    assert '"reserved_support_generated": false' in output
    assert '"development_execution_authorized": false' in output


def test_v3_execution_cli_without_flag_fails_before_output_creation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    successor, _, generator, analysis, _ = _inputs()
    plan_dir = tmp_path / "plan"
    output_dir = tmp_path / "execution"
    write_stage2g_v3_development_plan_package(
        successor_contract=successor,
        generator_spec=generator,
        analysis_spec=analysis,
        output_dir=plan_dir,
        repo_root=REPO_ROOT,
    )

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

    output = capsys.readouterr().out
    assert '"valid": false' in output
    assert "explicit execution authorization" in output
    assert not output_dir.exists()


def test_runner_configuration_forbids_later_roles_and_model_inference() -> None:
    assert RUNNER_CONFIGURATION["authorized_role"] == "V3_SUCCESSOR_DEVELOPMENT"
    assert RUNNER_CONFIGURATION["all_other_reserved_roles"] == "forbidden"
    assert RUNNER_CONFIGURATION["model_inference"] == "forbidden"
    assert RUNNER_CONFIGURATION["OOD_zero_MAD_action"] == "fail_closed"
    assert RUNNER_CONFIGURATION["OOD_numeric_epsilon_or_floor"] == "forbidden"
    assert RUNNER_CONFIGURATION["OOD_post_support_feature_exclusion"] == "forbidden"
