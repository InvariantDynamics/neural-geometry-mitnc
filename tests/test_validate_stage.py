from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def load_validate_stage_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "validate_stage.py"
    spec = importlib.util.spec_from_file_location("validate_stage", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["validate_stage"] = module
    spec.loader.exec_module(module)
    return module


def test_validate_stage_exposes_expected_stages() -> None:
    module = load_validate_stage_module()

    assert {
        "docs",
        "activation-observer",
        "known-geometry-contract",
        "known-geometry-generator",
        "known-geometry-analysis-spec",
        "known-geometry-calibration-lock",
        "known-geometry-primary-evaluator",
        "known-geometry-v2-redesign",
        "known-geometry-v2-development-plan",
        "known-geometry-v2-development-runner",
        "known-geometry-v2-preregistration",
        "known-geometry-v2-calibration-runner",
        "known-geometry-v2-primary-evaluator",
        "known-geometry-stage2g-preregistration",
        "known-geometry-stage2g-generator",
        "known-geometry-stage2g-analysis-spec",
        "known-geometry-stage2g-training-calibration-runner",
        "known-geometry-stage2g-v2-redesign",
        "known-geometry-stage2g-v2-generator",
        "known-geometry-stage2g-v2-analysis-spec",
        "known-geometry-stage2g-v2-development-plan",
        "known-geometry-stage2g-v2-development-runner",
        "known-geometry-stage2g-v2-operational-failure-review",
        "known-geometry-stage2g-v3-successor-contract",
        "known-geometry-stage2g-v3-generator",
        "known-geometry-stage2g-v3-analysis-spec",
        "known-geometry-stage2g-v3-development-plan",
        "known-geometry-stage2g-v3-development-runner",
        "known-geometry-stage2g-v3-failure-review",
        "capacity-jump-preregistration",
        "capacity-jump-analysis-runner-contract",
        "capacity-jump-cell-universe-amendment",
        "capacity-jump-asset-binding",
        "capacity-jump-resource-readiness",
        "capacity-jump-runner-conformance",
        "llama-cpp-tomography-adapter-runner",
        "reference-capture-remediation",
        "reference-capture-v2-runner",
        "reference-capture-v2-failure-review",
        "pythia70m-finiteness-canary",
        "pythia70m-finiteness-canary-failure-review",
        "reference-capture-v3-contract",
        "reference-capture-v3-runner",
        "inkling2-model-catalog",
        "inkling2-model-atlas",
        "inkling2-model-atlas-v2",
        "inkling2-model-atlas-capture",
        "inkling2-model-atlas-capture-v2",
        "inkling2-module-taps",
        "inkling2-module-taps-expanded",
        "inkling2-neuron-head-taps",
        "inkling2-neuron-head-taps-v4",
        "inkling2-module-taps-long-context",
        "prompt-fixtures",
        "synthetic",
        "core",
        "no-model",
        "no-model-repo-local",
    } <= set(module.STAGES)
    assert any(step.check == "docs_link_scan" for step in module.STAGES["docs"])
    assert any(step.check == "docs_secret_scan" for step in module.STAGES["docs"])
    assert any(step.check == "docs_placeholder_scan" for step in module.STAGES["docs"])
    assert any(step.command == ("git", "diff", "--check") for step in module.STAGES["docs"])
    known_geometry_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-protocol",
        "--protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(step.command == known_geometry_command for step in module.STAGES["known-geometry-contract"])
    assert any(step.command == known_geometry_command for step in module.STAGES["no-model"])
    known_geometry_generator_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-generator-validation",
        "--repo-root",
        ".",
        "--protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_generator_command
        for step in module.STAGES["known-geometry-generator"]
    )
    assert any(step.command == known_geometry_generator_command for step in module.STAGES["no-model"])
    known_geometry_analysis_spec_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-analysis-spec",
        "--repo-root",
        ".",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
        "--protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_analysis_spec_command
        for step in module.STAGES["known-geometry-analysis-spec"]
    )
    assert any(
        step.command == known_geometry_analysis_spec_command for step in module.STAGES["no-model"]
    )
    known_geometry_calibration_lock_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-calibration-lock",
        "--repo-root",
        ".",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
        "--protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_calibration_lock_command
        for step in module.STAGES["known-geometry-calibration-lock"]
    )
    assert any(
        step.command == known_geometry_calibration_lock_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_primary_evaluator_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-primary-evaluation",
        "--repo-root",
        ".",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
        "--protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_primary_evaluator_command
        for step in module.STAGES["known-geometry-primary-evaluator"]
    )
    assert any(
        step.command == known_geometry_primary_evaluator_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_v2_redesign_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-v2-redesign",
        "--repo-root",
        ".",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json",
        "--v1-protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--v1-analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
    )
    assert any(
        step.command == known_geometry_v2_redesign_command
        for step in module.STAGES["known-geometry-v2-redesign"]
    )
    assert any(
        step.command == known_geometry_v2_redesign_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_v2_development_plan_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-v2-development-plan",
        "--repo-root",
        ".",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json",
        "--v1-protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--v1-analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
    )
    assert any(
        step.command == known_geometry_v2_development_plan_command
        for step in module.STAGES["known-geometry-v2-development-plan"]
    )
    assert any(
        step.command == known_geometry_v2_development_plan_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_v2_development_runner_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-v2-development-runner",
        "--repo-root",
        ".",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json",
        "--v1-protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--v1-analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_v2_development_runner_command
        for step in module.STAGES["known-geometry-v2-development-runner"]
    )
    assert any(
        step.command == known_geometry_v2_development_runner_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_v2_preregistration_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-v2-preregistration",
        "--repo-root",
        ".",
        "--spec",
        "protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json",
        "--v1-protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--v1-analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_v2_preregistration_command
        for step in module.STAGES["known-geometry-v2-preregistration"]
    )
    assert any(
        step.command == known_geometry_v2_preregistration_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_v2_calibration_runner_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-v2-calibration-runner",
        "--repo-root",
        ".",
        "--preregistration",
        "protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json",
        "--v1-protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--v1-analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_v2_calibration_runner_command
        for step in module.STAGES["known-geometry-v2-calibration-runner"]
    )
    assert any(
        step.command == known_geometry_v2_calibration_runner_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_v2_primary_evaluator_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-v2-primary-evaluator",
        "--repo-root",
        ".",
        "--preregistration",
        "protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json",
        "--v1-protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--v1-analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_v2_primary_evaluator_command
        for step in module.STAGES["known-geometry-v2-primary-evaluator"]
    )
    assert any(
        step.command == known_geometry_v2_primary_evaluator_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_v2_replication_evaluator_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-v2-replication-evaluator",
        "--repo-root",
        ".",
        "--preregistration",
        "protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json",
        "--v1-protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--v1-analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_v2_replication_evaluator_command
        for step in module.STAGES["known-geometry-v2-replication-evaluator"]
    )
    assert any(
        step.command == known_geometry_v2_replication_evaluator_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_preregistration_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-preregistration",
        "--repo-root",
        ".",
        "--spec",
        "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json",
        "--v2-preregistration",
        "protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json",
        "--v2-redesign-spec",
        "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json",
        "--v1-protocol",
        "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
        "--v1-analysis-spec",
        "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_preregistration_command
        for step in module.STAGES["known-geometry-stage2g-preregistration"]
    )
    assert any(
        step.command == known_geometry_stage2g_preregistration_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_generator_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-generator",
        "--repo-root",
        ".",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json",
        "--preregistration",
        "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_generator_command
        for step in module.STAGES["known-geometry-stage2g-generator"]
    )
    assert any(
        step.command == known_geometry_stage2g_generator_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_analysis_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-analysis-spec",
        "--repo-root",
        ".",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json",
        "--preregistration",
        "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_analysis_command
        for step in module.STAGES["known-geometry-stage2g-analysis-spec"]
    )
    assert any(
        step.command == known_geometry_stage2g_analysis_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_runner_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-training-calibration-runner",
        "--repo-root",
        ".",
        "--preregistration",
        "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_runner_command
        for step in module.STAGES[
            "known-geometry-stage2g-training-calibration-runner"
        ]
    )
    assert any(
        step.command == known_geometry_stage2g_runner_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v2_redesign_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v2-redesign",
        "--repo-root",
        ".",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
        "--preregistration",
        "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
        "--failure-review",
        "docs/reviews/stage2g-known-geometry-calibration-failure-review-2026-08-02.md",
    )
    assert any(
        step.command == known_geometry_stage2g_v2_redesign_command
        for step in module.STAGES["known-geometry-stage2g-v2-redesign"]
    )
    assert any(
        step.command == known_geometry_stage2g_v2_redesign_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v2_generator_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v2-generator",
        "--repo-root",
        ".",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_v2_generator_command
        for step in module.STAGES["known-geometry-stage2g-v2-generator"]
    )
    assert any(
        step.command == known_geometry_stage2g_v2_generator_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v2_analysis_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v2-analysis-spec",
        "--repo-root",
        ".",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_v2_analysis_command
        for step in module.STAGES["known-geometry-stage2g-v2-analysis-spec"]
    )
    assert any(
        step.command == known_geometry_stage2g_v2_analysis_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v2_development_plan_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v2-development-plan",
        "--repo-root",
        ".",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_v2_development_plan_command
        for step in module.STAGES[
            "known-geometry-stage2g-v2-development-plan"
        ]
    )
    assert any(
        step.command == known_geometry_stage2g_v2_development_plan_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v2_development_runner_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v2-development-runner",
        "--repo-root",
        ".",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_v2_development_runner_command
        for step in module.STAGES[
            "known-geometry-stage2g-v2-development-runner"
        ]
    )
    assert any(
        step.command == known_geometry_stage2g_v2_development_runner_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v2_failure_review_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v2-operational-failure-review",
        "--repo-root",
        ".",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json",
        "--failure-review",
        "docs/reviews/stage2g-v2-development-operational-failure-review-2026-08-03.md",
    )
    assert any(
        step.command == known_geometry_stage2g_v2_failure_review_command
        for step in module.STAGES[
            "known-geometry-stage2g-v2-operational-failure-review"
        ]
    )
    assert any(
        step.command == known_geometry_stage2g_v2_failure_review_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v3_successor_contract_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v3-successor-contract",
        "--repo-root",
        ".",
        "--contract",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json",
        "--preregistration",
        "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json",
        "--failure-review",
        "docs/reviews/stage2g-v2-development-operational-failure-review-2026-08-03.md",
    )
    assert any(
        step.command == known_geometry_stage2g_v3_successor_contract_command
        for step in module.STAGES[
            "known-geometry-stage2g-v3-successor-contract"
        ]
    )
    assert any(
        step.command == known_geometry_stage2g_v3_successor_contract_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v3_generator_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v3-generator",
        "--repo-root",
        ".",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json",
        "--successor-contract",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
        "--v2-generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_v3_generator_command
        for step in module.STAGES["known-geometry-stage2g-v3-generator"]
    )
    assert any(
        step.command == known_geometry_stage2g_v3_generator_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v3_analysis_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v3-analysis-spec",
        "--repo-root",
        ".",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_premeasurement_analysis_spec_v1.json",
        "--successor-contract",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
        "--v2-analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json",
        "--v3-generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json",
        "--v2-generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_v3_analysis_command
        for step in module.STAGES["known-geometry-stage2g-v3-analysis-spec"]
    )
    assert any(
        step.command == known_geometry_stage2g_v3_analysis_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v3_development_plan_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v3-development-plan",
        "--repo-root",
        ".",
        "--successor-contract",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_premeasurement_analysis_spec_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_v3_development_plan_command
        for step in module.STAGES["known-geometry-stage2g-v3-development-plan"]
    )
    assert any(
        step.command == known_geometry_stage2g_v3_development_plan_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v3_development_runner_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v3-development-runner",
        "--repo-root",
        ".",
        "--successor-contract",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_premeasurement_analysis_spec_v1.json",
        "--formal-metric-protocol",
        "protocols/metric_contracts/sno_formal_metrics_v1.json",
    )
    assert any(
        step.command == known_geometry_stage2g_v3_development_runner_command
        for step in module.STAGES["known-geometry-stage2g-v3-development-runner"]
    )
    assert any(
        step.command == known_geometry_stage2g_v3_development_runner_command
        for step in module.STAGES["no-model"]
    )
    known_geometry_stage2g_v3_failure_review_command = (
        "uv",
        "run",
        "ng-validate-known-geometry-stage2g-v3-failure-review",
        "--repo-root",
        ".",
        "--successor-contract",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json",
        "--redesign-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
        "--generator-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json",
        "--analysis-spec",
        "protocols/measurement_contracts/known_geometry_stage2g_v3_premeasurement_analysis_spec_v1.json",
        "--failure-review",
        "docs/reviews/stage2g-v3-development-failure-review-2026-08-04.md",
    )
    assert any(
        step.command == known_geometry_stage2g_v3_failure_review_command
        for step in module.STAGES["known-geometry-stage2g-v3-failure-review"]
    )
    assert any(
        step.command == known_geometry_stage2g_v3_failure_review_command
        for step in module.STAGES["no-model"]
    )
    capacity_jump_command = (
        "uv",
        "run",
        "ng-validate-capacity-jump-preregistration",
        "--repo-root",
        ".",
        "--spec",
        "protocols/measurement_contracts/neural_geometry_capacity_jump_preregistration_v1.json",
        "--model-registry",
        "protocols/models/small_causal_lms_v0.json",
        "--failure-review",
        "docs/reviews/stage2g-v3-development-failure-review-2026-08-04.md",
    )
    assert any(
        step.command == capacity_jump_command
        for step in module.STAGES["capacity-jump-preregistration"]
    )
    assert any(
        step.command == capacity_jump_command for step in module.STAGES["no-model"]
    )
    capacity_analysis_runner_command = (
        "uv",
        "run",
        "ng-validate-capacity-jump-analysis-runner-contract",
        "--repo-root",
        ".",
        "--contract",
        "protocols/measurement_contracts/neural_geometry_capacity_jump_analysis_runner_contract_v1.json",
        "--preregistration",
        "protocols/measurement_contracts/neural_geometry_capacity_jump_preregistration_v1.json",
        "--model-registry",
        "protocols/models/small_causal_lms_v0.json",
    )
    assert any(
        step.command == capacity_analysis_runner_command
        for step in module.STAGES["capacity-jump-analysis-runner-contract"]
    )
    assert any(
        step.command == capacity_analysis_runner_command
        for step in module.STAGES["no-model"]
    )
    capacity_cell_universe_command = (
        "uv",
        "run",
        "ng-validate-capacity-jump-cell-universe-amendment",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == capacity_cell_universe_command
        for step in module.STAGES["capacity-jump-cell-universe-amendment"]
    )
    assert any(
        step.command == capacity_cell_universe_command
        for step in module.STAGES["no-model"]
    )
    capacity_asset_binding_command = (
        "uv",
        "run",
        "ng-validate-capacity-jump-asset-binding",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == capacity_asset_binding_command
        for step in module.STAGES["capacity-jump-asset-binding"]
    )
    assert any(
        step.command == capacity_asset_binding_command
        for step in module.STAGES["no-model"]
    )
    capacity_runner_command = (
        "uv",
        "run",
        "ng-validate-capacity-jump-runner",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == capacity_runner_command
        for step in module.STAGES["capacity-jump-runner-conformance"]
    )
    assert any(
        step.command == capacity_runner_command for step in module.STAGES["no-model"]
    )
    capacity_resource_command = (
        "uv",
        "run",
        "ng-validate-capacity-jump-resource-readiness",
        "--repo-root",
        ".",
    )
    capacity_calibrator_command = (
        "uv",
        "run",
        "ng-validate-capacity-jump-load-calibrator",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == capacity_resource_command
        for step in module.STAGES["capacity-jump-resource-readiness"]
    )
    assert any(
        step.command == capacity_calibrator_command
        for step in module.STAGES["capacity-jump-resource-readiness"]
    )
    assert any(
        step.command == capacity_resource_command for step in module.STAGES["no-model"]
    )
    assert any(
        step.command == capacity_calibrator_command for step in module.STAGES["no-model"]
    )
    reference_remediation_command = (
        "uv",
        "run",
        "ng-validate-reference-capture-remediation",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == reference_remediation_command
        for step in module.STAGES["reference-capture-remediation"]
    )
    assert any(
        step.command == reference_remediation_command
        for step in module.STAGES["no-model"]
    )
    reference_v2_command = (
        "uv",
        "run",
        "ng-validate-pythia70m-reference-capture-v2",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == reference_v2_command
        for step in module.STAGES["reference-capture-v2-runner"]
    )
    assert any(
        step.command == reference_v2_command for step in module.STAGES["no-model"]
    )
    reference_v2_failure_review_command = (
        "uv",
        "run",
        "ng-validate-pythia70m-reference-capture-v2-failure-review",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == reference_v2_failure_review_command
        for step in module.STAGES["reference-capture-v2-failure-review"]
    )
    assert any(
        step.command == reference_v2_failure_review_command
        for step in module.STAGES["no-model"]
    )
    finiteness_canary_command = (
        "uv",
        "run",
        "ng-validate-pythia70m-finiteness-canary",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == finiteness_canary_command
        for step in module.STAGES["pythia70m-finiteness-canary"]
    )
    assert any(
        step.command == finiteness_canary_command
        for step in module.STAGES["no-model"]
    )
    finiteness_canary_failure_review_command = (
        "uv",
        "run",
        "ng-validate-pythia70m-finiteness-canary-failure-review",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == finiteness_canary_failure_review_command
        for step in module.STAGES["pythia70m-finiteness-canary-failure-review"]
    )
    assert any(
        step.command == finiteness_canary_failure_review_command
        for step in module.STAGES["no-model"]
    )
    reference_v3_contract_command = (
        "uv",
        "run",
        "ng-validate-pythia70m-reference-capture-v3-contract",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == reference_v3_contract_command
        for step in module.STAGES["reference-capture-v3-contract"]
    )
    assert any(
        step.command == reference_v3_contract_command
        for step in module.STAGES["no-model"]
    )
    reference_v3_runner_command = (
        "uv",
        "run",
        "ng-validate-pythia70m-reference-capture-v3-runner",
        "--repo-root",
        ".",
    )
    assert any(
        step.command == reference_v3_runner_command
        for step in module.STAGES["reference-capture-v3-runner"]
    )
    assert any(
        step.command == reference_v3_runner_command
        for step in module.STAGES["no-model"]
    )
    assert not any(
        step.command is not None
        and "ng-run-pythia70m-reference-capture-v3" in step.command
        for step in module.STAGES["no-model"]
    )
    assert not any(
        step.command is not None
        and any(part.startswith("ng-run-capacity-jump") for part in step.command)
        for step in module.STAGES["no-model"]
    )
    neuron_head_protocol_command = (
        "uv",
        "run",
        "ng-run-inkling2-module-tap-capture-v3",
        "--validate-protocol",
    )
    assert any(
        step.command == neuron_head_protocol_command
        for step in module.STAGES["inkling2-neuron-head-taps"]
    )
    assert any(
        step.command == neuron_head_protocol_command
        for step in module.STAGES["no-model"]
    )
    neuron_head_v4_protocol_command = (
        "uv",
        "run",
        "ng-run-inkling2-module-tap-capture-v4",
        "--validate-protocol",
    )
    assert any(
        step.command == neuron_head_v4_protocol_command
        for step in module.STAGES["inkling2-neuron-head-taps-v4"]
    )
    assert any(
        step.command == neuron_head_v4_protocol_command
        for step in module.STAGES["no-model"]
    )
    local_no_model = module.STAGES["no-model-repo-local"]
    assert local_no_model[0].command == (
        "uv",
        "run",
        "pytest",
        "-q",
        "--ignore=tests/test_system_resonance_g4_conformance.py",
        "--ignore=tests/test_system_resonance_g5_localization.py",
        "--ignore=tests/test_system_resonance_g5_execution.py",
        "--ignore=tests/test_system_resonance_model_snapshot_attestation.py",
    )
    assert local_no_model[1:] == module.STAGES["no-model"][1:]


def test_validate_stage_dry_run_does_not_execute_commands(capsys: pytest.CaptureFixture[str]) -> None:
    module = load_validate_stage_module()

    result = module.main(["activation-observer", "--dry-run", "--repo-root", str(Path.cwd())])

    output = capsys.readouterr().out
    assert result == 0
    assert "## validation stage: activation-observer" in output
    assert "uv run pytest" in output


def test_validate_stage_docs_scan_rejects_placeholder_marker(tmp_path: Path) -> None:
    module = load_validate_stage_module()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bad.md").write_text("This contains TODO drift.\n")

    with pytest.raises(RuntimeError, match="placeholder-marker scan found markers"):
        module.check_docs_placeholders(tmp_path)


def test_validate_stage_docs_scan_rejects_secret_marker(tmp_path: Path) -> None:
    module = load_validate_stage_module()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bad.md").write_text("password = not-a-real-secret\n")

    with pytest.raises(RuntimeError, match="secret-marker scan found markers"):
        module.check_docs_secrets(tmp_path)


def test_validate_stage_docs_link_scan_accepts_local_external_and_anchor_links(tmp_path: Path) -> None:
    module = load_validate_stage_module()
    docs = tmp_path / "docs"
    docs.mkdir()
    (tmp_path / "README.md").write_text("[Docs](docs/guide.md) [Web](https://example.com) [Here](#section)\n")
    (docs / "guide.md").write_text("# Guide\n")

    module.check_docs_links(tmp_path)


def test_validate_stage_docs_link_scan_rejects_missing_local_target(tmp_path: Path) -> None:
    module = load_validate_stage_module()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text("[Missing](not-here.md)\n")

    with pytest.raises(RuntimeError, match="local-link scan found missing targets"):
        module.check_docs_links(tmp_path)
