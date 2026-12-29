#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote


SECRET_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"AKIA[0-9A-Z]{16}",
        r"BEGIN (RSA|OPENSSH|EC|DSA) PRIVATE KEY",
        r"xox[baprs]-",
        r"ghp_[A-Za-z0-9_]+",
        r"sk-[A-Za-z0-9]{20,}",
        r"password\s*[:=]",
        r"secret\s*[:=]",
    ]
]

PLACEHOLDER_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"\bTODO\b",
        r"\bTBD\b",
        r"\bFIXME\b",
        r"\[\[",
        r"\]\]",
        r"<placeholder>",
        r"lorem ipsum",
    ]
]


@dataclass(frozen=True)
class Step:
    name: str
    command: tuple[str, ...] | None = None
    check: str | None = None


CheckFn = Callable[[Path], None]


def iter_markdown_files(root: Path) -> list[Path]:
    targets = [root / "README.md", root / "docs"]
    files: list[Path] = []
    for target in targets:
        if target.is_file() and target.suffix == ".md":
            files.append(target)
        elif target.is_dir():
            files.extend(sorted(target.rglob("*.md")))
    return sorted(set(files))


def scan_markdown(root: Path, *, patterns: list[re.Pattern[str]], label: str) -> None:
    findings: list[str] = []
    for path in iter_markdown_files(root):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(lines, start=1):
            if any(pattern.search(line) for pattern in patterns):
                findings.append(f"{path.relative_to(root)}:{line_number}: {line.strip()}")
    if findings:
        joined = "\n".join(findings[:100])
        overflow = "" if len(findings) <= 100 else f"\n... {len(findings) - 100} more"
        raise RuntimeError(f"{label} scan found markers:\n{joined}{overflow}")


def check_docs_secrets(root: Path) -> None:
    scan_markdown(root, patterns=SECRET_PATTERNS, label="secret-marker")


def check_docs_placeholders(root: Path) -> None:
    scan_markdown(root, patterns=PLACEHOLDER_PATTERNS, label="placeholder-marker")


def check_docs_links(root: Path) -> None:
    missing: list[str] = []
    link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for markdown_path in iter_markdown_files(root):
        in_fence = False
        for line_number, line in enumerate(markdown_path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for raw_target in link_pattern.findall(line):
                target = raw_target.strip().strip("<>").split(maxsplit=1)[0]
                if not target or target.startswith(("#", "http://", "https://", "mailto:", "app://")):
                    continue
                path_text = unquote(target.split("#", 1)[0].split("?", 1)[0])
                if not path_text:
                    continue
                resolved = (markdown_path.parent / path_text).resolve()
                if not resolved.exists():
                    missing.append(f"{markdown_path.relative_to(root)}:{line_number}: {target}")
    if missing:
        joined = "\n".join(missing[:100])
        overflow = "" if len(missing) <= 100 else f"\n... {len(missing) - 100} more"
        raise RuntimeError(f"local-link scan found missing targets:\n{joined}{overflow}")


CHECKS: dict[str, CheckFn] = {
    "docs_link_scan": check_docs_links,
    "docs_secret_scan": check_docs_secrets,
    "docs_placeholder_scan": check_docs_placeholders,
}


STAGES: dict[str, tuple[Step, ...]] = {
    "docs": (
        Step("diff whitespace", command=("git", "diff", "--check")),
        Step("docs local-link scan", check="docs_link_scan"),
        Step("docs secret-marker scan", check="docs_secret_scan"),
        Step("docs placeholder-marker scan", check="docs_placeholder_scan"),
    ),
    "activation-observer": (
        Step(
            "activation observer tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_model_ladder.py",
                "tests/test_signature_fidelity_activation_observer_gate.py",
                "tests/test_signature_fidelity_activation_observer_family.py",
                "tests/test_signature_fidelity_activation_observer_readout.py",
                "-q",
            ),
        ),
    ),
    "known-geometry-contract": (
        Step(
            "known-geometry preregistration tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_protocol.py",
                "tests/test_formal_metrics.py",
                "tests/test_cli_validation.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry preregistration contract",
            command=(
                "uv",
                "run",
                "ng-validate-known-geometry-protocol",
                "--protocol",
                "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
                "--formal-metric-protocol",
                "protocols/metric_contracts/sno_formal_metrics_v1.json",
            ),
        ),
    ),
    "known-geometry-generator": (
        Step(
            "known-geometry generator tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_generator.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry deterministic generator validation",
            command=(
                "uv",
                "run",
                "ng-validate-known-geometry-generator-validation",
                "--repo-root",
                ".",
                "--protocol",
                "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
                "--formal-metric-protocol",
                "protocols/metric_contracts/sno_formal_metrics_v1.json",
            ),
        ),
    ),
    "known-geometry-analysis-spec": (
        Step(
            "known-geometry pre-calibration analysis specification tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_analysis_spec.py",
                "tests/test_known_geometry_generator.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry pre-calibration analysis specification",
            command=(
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
            ),
        ),
    ),
    "known-geometry-calibration-lock": (
        Step(
            "known-geometry calibration-lock tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_calibration_lock.py",
                "tests/test_known_geometry_analysis_spec.py",
                "tests/test_known_geometry_generator.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_formal_metrics.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry calibration-lock deterministic validation",
            command=(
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
            ),
        ),
    ),
    "known-geometry-primary-evaluator": (
        Step(
            "known-geometry primary-evaluator tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_primary_evaluation.py",
                "tests/test_known_geometry_calibration_lock.py",
                "tests/test_known_geometry_analysis_spec.py",
                "tests/test_known_geometry_generator.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_formal_metrics.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry primary-evaluator preflight",
            command=(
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
            ),
        ),
    ),
    "known-geometry-v2-redesign": (
        Step(
            "known-geometry v2 redesign contract tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_v2_redesign.py",
                "tests/test_known_geometry_primary_evaluation.py",
                "tests/test_known_geometry_calibration_lock.py",
                "tests/test_known_geometry_analysis_spec.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry v2 redesign contract",
            command=(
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
            ),
        ),
    ),
    "known-geometry-v2-development-plan": (
        Step(
            "known-geometry v2 development-plan tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_v2_development_plan.py",
                "tests/test_known_geometry_v2_redesign.py",
                "tests/test_known_geometry_primary_evaluation.py",
                "tests/test_known_geometry_calibration_lock.py",
                "tests/test_known_geometry_analysis_spec.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry v2 development-plan preflight",
            command=(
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
            ),
        ),
    ),
    "known-geometry-v2-development-runner": (
        Step(
            "known-geometry v2 development-runner tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_v2_development_runner.py",
                "tests/test_known_geometry_v2_development_plan.py",
                "tests/test_known_geometry_v2_redesign.py",
                "tests/test_known_geometry_primary_evaluation.py",
                "tests/test_known_geometry_calibration_lock.py",
                "tests/test_known_geometry_analysis_spec.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry v2 development-runner preflight",
            command=(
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
            ),
        ),
    ),
    "known-geometry-v2-preregistration": (
        Step(
            "known-geometry v2 preregistration tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_v2_preregistration.py",
                "tests/test_known_geometry_v2_development_runner.py",
                "tests/test_known_geometry_v2_development_plan.py",
                "tests/test_known_geometry_v2_redesign.py",
                "tests/test_known_geometry_primary_evaluation.py",
                "tests/test_known_geometry_calibration_lock.py",
                "tests/test_known_geometry_analysis_spec.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry v2 calibration and held-out preregistration",
            command=(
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
            ),
        ),
    ),
    "known-geometry-v2-calibration-runner": (
        Step(
            "known-geometry v2 calibration-runner tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_v2_calibration_runner.py",
                "tests/test_known_geometry_v2_preregistration.py",
                "tests/test_known_geometry_v2_development_runner.py",
                "tests/test_known_geometry_v2_development_plan.py",
                "tests/test_known_geometry_v2_redesign.py",
                "tests/test_known_geometry_primary_evaluation.py",
                "tests/test_known_geometry_calibration_lock.py",
                "tests/test_known_geometry_analysis_spec.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry v2 calibration-runner preflight",
            command=(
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
            ),
        ),
    ),
    "known-geometry-v2-primary-evaluator": (
        Step(
            "known-geometry v2 primary-evaluator tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_v2_primary_evaluator.py",
                "tests/test_known_geometry_v2_calibration_runner.py",
                "tests/test_known_geometry_v2_preregistration.py",
                "tests/test_known_geometry_v2_development_runner.py",
                "tests/test_known_geometry_v2_development_plan.py",
                "tests/test_known_geometry_v2_redesign.py",
                "tests/test_known_geometry_primary_evaluation.py",
                "tests/test_known_geometry_calibration_lock.py",
                "tests/test_known_geometry_analysis_spec.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry v2 primary-evaluator payload-free preflight",
            command=(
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
            ),
        ),
    ),
    "known-geometry-v2-replication-evaluator": (
        Step(
            "known-geometry v2 replication-evaluator tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_v2_replication_evaluator.py",
                "tests/test_known_geometry_v2_primary_evaluator.py",
                "tests/test_known_geometry_v2_calibration_runner.py",
                "tests/test_known_geometry_v2_preregistration.py",
                "tests/test_known_geometry_v2_development_runner.py",
                "tests/test_known_geometry_v2_development_plan.py",
                "tests/test_known_geometry_v2_redesign.py",
                "tests/test_known_geometry_primary_evaluation.py",
                "tests/test_known_geometry_calibration_lock.py",
                "tests/test_known_geometry_analysis_spec.py",
                "tests/test_known_geometry_protocol.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry v2 replication-evaluator payload-free preflight",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-preregistration": (
        Step(
            "known-geometry Stage 2G preregistration tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_preregistration.py",
                "tests/test_known_geometry_v2_preregistration.py",
                "tests/test_formal_metrics.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G model-entry preregistration",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-generator": (
        Step(
            "known-geometry Stage 2G generator tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_generator.py",
                "tests/test_known_geometry_stage2g_preregistration.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G payload-free deterministic generator",
            command=(
                "uv",
                "run",
                "ng-validate-known-geometry-stage2g-generator",
                "--repo-root",
                ".",
                "--generator-spec",
                "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json",
                "--preregistration",
                "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json",
            ),
        ),
    ),
    "known-geometry-stage2g-analysis-spec": (
        Step(
            "known-geometry Stage 2G premeasurement analysis tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_analysis_spec.py",
                "tests/test_known_geometry_stage2g_generator.py",
                "tests/test_known_geometry_stage2g_preregistration.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G payload-free premeasurement analysis specification",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-training-calibration-runner": (
        Step(
            "known-geometry Stage 2G training/calibration runner tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_training_calibration_runner.py",
                "tests/test_known_geometry_stage2g_analysis_spec.py",
                "tests/test_known_geometry_stage2g_generator.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G payload-free training/calibration runner preflight",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v2-redesign": (
        Step(
            "known-geometry Stage 2G v2 redesign contract tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v2_redesign.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 payload-free redesign contract",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v2-generator": (
        Step(
            "known-geometry Stage 2G v2 generator tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v2_generator.py",
                "tests/test_known_geometry_stage2g_v2_redesign.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 payload-free deterministic generator",
            command=(
                "uv",
                "run",
                "ng-validate-known-geometry-stage2g-v2-generator",
                "--repo-root",
                ".",
                "--generator-spec",
                "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json",
                "--redesign-spec",
                "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
            ),
        ),
    ),
    "known-geometry-stage2g-v2-analysis-spec": (
        Step(
            "known-geometry Stage 2G v2 analysis tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v2_analysis_spec.py",
                "tests/test_known_geometry_stage2g_v2_generator.py",
                "tests/test_known_geometry_stage2g_v2_redesign.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 payload-free premeasurement analysis specification",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v2-development-plan": (
        Step(
            "known-geometry Stage 2G v2 development-plan tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v2_development_plan.py",
                "tests/test_known_geometry_stage2g_v2_analysis_spec.py",
                "tests/test_known_geometry_stage2g_v2_generator.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 payload-free development execution plan",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v2-development-runner": (
        Step(
            "known-geometry Stage 2G v2 development-runner tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v2_development_runner.py",
                "tests/test_known_geometry_stage2g_v2_development_plan.py",
                "tests/test_known_geometry_stage2g_v2_analysis_spec.py",
                "tests/test_known_geometry_stage2g_v2_generator.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 guarded development-runner preflight",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v2-operational-failure-review": (
        Step(
            "known-geometry Stage 2G v2 operational-failure review tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v2_operational_failure_review.py",
                "tests/test_known_geometry_stage2g_v2_development_runner.py",
                "tests/test_known_geometry_stage2g_v2_analysis_spec.py",
                "tests/test_known_geometry_stage2g_v2_generator.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 payload-free operational-failure review",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v3-successor-contract": (
        Step(
            "known-geometry Stage 2G v3 successor-contract tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v3_successor_contract.py",
                "tests/test_known_geometry_stage2g_v2_operational_failure_review.py",
                "tests/test_known_geometry_stage2g_v2_analysis_spec.py",
                "tests/test_known_geometry_stage2g_v2_generator.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 payload-free successor contract",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v3-generator": (
        Step(
            "known-geometry Stage 2G v3 generator tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v3_generator.py",
                "tests/test_known_geometry_stage2g_v3_successor_contract.py",
                "tests/test_known_geometry_stage2g_v2_generator.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 payload-free generator",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v3-analysis-spec": (
        Step(
            "known-geometry Stage 2G v3 analysis tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v3_analysis_spec.py",
                "tests/test_known_geometry_stage2g_v3_generator.py",
                "tests/test_known_geometry_stage2g_v3_successor_contract.py",
                "tests/test_known_geometry_stage2g_v2_analysis_spec.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 payload-free analysis",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v3-development-plan": (
        Step(
            "known-geometry Stage 2G v3 development-plan tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v3_development_plan.py",
                "tests/test_known_geometry_stage2g_v3_analysis_spec.py",
                "tests/test_known_geometry_stage2g_v3_generator.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 payload-free development plan",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v3-development-runner": (
        Step(
            "known-geometry Stage 2G v3 development-runner tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v3_development_runner.py",
                "tests/test_known_geometry_stage2g_v3_development_plan.py",
                "tests/test_known_geometry_stage2g_v3_analysis_spec.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 guarded development-runner preflight",
            command=(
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
            ),
        ),
    ),
    "known-geometry-stage2g-v3-failure-review": (
        Step(
            "known-geometry Stage 2G v3 development-failure review tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_known_geometry_stage2g_v3_failure_review.py",
                "tests/test_known_geometry_stage2g_v3_development_runner.py",
                "tests/test_known_geometry_stage2g_v3_development_plan.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 payload-free development-failure review",
            command=(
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
            ),
        ),
    ),
    "capacity-jump-preregistration": (
        Step(
            "410M-versus-12B capacity-jump preregistration tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_capacity_jump_preregistration.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free 410M-versus-12B capacity-jump preregistration",
            command=(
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
            ),
        ),
    ),
    "capacity-jump-analysis-runner-contract": (
        Step(
            "capacity-jump analysis-and-runner contract tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_capacity_jump_analysis_runner_contract.py",
                "tests/test_capacity_jump_preregistration.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free capacity-jump analysis-and-runner contract",
            command=(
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
            ),
        ),
    ),
    "capacity-jump-cell-universe-amendment": (
        Step(
            "capacity-jump cell-universe amendment tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_capacity_jump_cell_universe_amendment.py",
                "tests/test_capacity_jump_analysis_runner_contract.py",
                "tests/test_capacity_jump_preregistration.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free capacity-jump cell-universe amendment",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-cell-universe-amendment",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "capacity-jump-asset-binding": (
        Step(
            "capacity-jump asset-binding contract and synthetic conformance tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_capacity_jump_asset_binding.py",
                "tests/test_capacity_jump_cell_universe_amendment.py",
                "tests/test_capacity_jump_analysis_runner_contract.py",
                "tests/test_capacity_jump_preregistration.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free capacity-jump asset-binding contract",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-asset-binding",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "capacity-jump-resource-readiness": (
        Step(
            "capacity-jump resource amendment, load-calibrator, and runner tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_capacity_jump_resource_readiness.py",
                "tests/test_capacity_jump_load_calibration.py",
                "tests/test_capacity_jump_runner.py",
                "tests/test_capacity_jump_asset_binding.py",
                "tests/test_capacity_jump_cell_universe_amendment.py",
                "tests/test_capacity_jump_analysis_runner_contract.py",
                "tests/test_capacity_jump_preregistration.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "static capacity-jump resource-readiness amendment",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-resource-readiness",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "synthetic-only capacity-jump load-calibrator conformance",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-load-calibrator",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free capacity-jump asset-binding contract",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-asset-binding",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "synthetic-only capacity-jump guarded-runner preflight",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-runner",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "capacity-jump-runner-conformance": (
        Step(
            "capacity-jump guarded-runner and synthetic-conformance tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_capacity_jump_runner.py",
                "tests/test_capacity_jump_asset_binding.py",
                "tests/test_capacity_jump_cell_universe_amendment.py",
                "tests/test_capacity_jump_analysis_runner_contract.py",
                "tests/test_capacity_jump_preregistration.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "synthetic-only capacity-jump guarded-runner preflight",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-runner",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "llama-cpp-tomography-adapter-runner": (
        Step(
            "llama.cpp tomography adapter runner static and synthetic tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_llama_cpp_tomography_adapter_runner.py",
                "tests/test_llama_cpp_tomography_adapter_contract.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "guarded llama.cpp tomography adapter runner preflight",
            command=(
                "uv",
                "run",
                "ng-validate-llama-cpp-tomography-adapter-runner",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "reference-capture-remediation": (
        Step(
            "payload-free reference-capture remediation tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_reference_capture_remediation.py",
                "tests/test_llama_cpp_tomography_adapter_runner.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free reference-capture remediation contract",
            command=(
                "uv",
                "run",
                "ng-validate-reference-capture-remediation",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "reference-capture-v2-runner": (
        Step(
            "payload-free Pythia-70M reference-capture v2 runner tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_reference_capture_v2_runner.py",
                "tests/test_reference_capture_remediation.py",
                "tests/test_llama_cpp_tomography_adapter_runner.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Pythia-70M reference-capture v2 runner preflight",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-reference-capture-v2",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "reference-capture-v2-failure-review": (
        Step(
            "payload-free Pythia-70M reference-capture v2 failure-review tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_reference_capture_v2_failure_review.py",
                "tests/test_reference_capture_v2_runner.py",
                "tests/test_reference_capture_remediation.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Pythia-70M reference-capture v2 failure review",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-reference-capture-v2-failure-review",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "pythia70m-finiteness-canary": (
        Step(
            "payload-free Pythia-70M finiteness-canary tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_reference_capture_finiteness_canary.py",
                "tests/test_reference_capture_v2_failure_review.py",
                "tests/test_reference_capture_v2_runner.py",
                "tests/test_reference_capture_remediation.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Pythia-70M finiteness-canary preflight",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-finiteness-canary",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "pythia70m-finiteness-canary-failure-review": (
        Step(
            "payload-free Pythia-70M finiteness-canary failure-review tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_reference_capture_finiteness_canary_failure_review.py",
                "tests/test_reference_capture_finiteness_canary.py",
                "tests/test_reference_capture_v2_failure_review.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Pythia-70M finiteness-canary failure review",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-finiteness-canary-failure-review",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "reference-capture-v3-contract": (
        Step(
            "payload-free Pythia-70M reference-capture v3 contract tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_reference_capture_v3_contract.py",
                "tests/test_reference_capture_finiteness_canary_failure_review.py",
                "tests/test_reference_capture_finiteness_canary.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Pythia-70M reference-capture v3 contract",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-reference-capture-v3-contract",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "reference-capture-v3-runner": (
        Step(
            "payload-free Pythia-70M reference-capture v3 runner tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_reference_capture_v3_runner.py",
                "tests/test_reference_capture_v3_contract.py",
                "tests/test_reference_capture_finiteness_canary_failure_review.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Pythia-70M reference-capture v3 runner preflight",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-reference-capture-v3-runner",
                "--repo-root",
                ".",
            ),
        ),
    ),
    "inkling2-model-catalog": (
        Step(
            "payload-free Inkling-2-Mini model catalog tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_inkling2_model_catalog.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini model catalog validator",
            command=("uv", "run", "ng-validate-inkling2-model-catalog"),
        ),
    ),
    "inkling2-model-atlas": (
        Step(
            "payload-free Neural Atlas Inkling model atlas tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_inkling2_model_catalog.py",
                "tests/test_neural_atlas_inkling2_model_atlas.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini model catalog validator",
            command=("uv", "run", "ng-validate-inkling2-model-catalog"),
        ),
    ),
    "inkling2-model-atlas-v2": (
        Step(
            "payload-free Neural Atlas Inkling model atlas v2 tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_neural_atlas_inkling2_model_atlas_v2.py",
                "tests/test_neural_atlas_inkling2_model_atlas.py",
                "tests/test_inkling2_model_atlas_capture.py",
                "tests/test_inkling2_model_catalog.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
    ),
    "inkling2-module-taps-long-context": (
        Step(
            "payload-free Inkling Model Atlas v4 long-context module-tap/routing tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_neural_atlas_inkling2_model_atlas_v4.py",
                "tests/test_neural_atlas_inkling2_model_atlas_v3.py",
                "tests/test_neural_atlas_folio_export.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
    ),
    "inkling2-module-taps-expanded": (
        Step(
            "payload-free Inkling-2-Mini long-context family, capture v2, diagnostics v2, and atlas v3 tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_inkling2_long_context_prompt_family.py",
                "tests/test_inkling2_module_tap_runtime_v2.py",
                "tests/test_inkling2_module_tap_capture_v2.py",
                "tests/test_neural_atlas_inkling2_model_atlas_v3.py",
                "tests/test_neural_atlas_folio_export.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini long-context prompt family validator",
            command=(
                "uv",
                "run",
                "ng-validate-inkling2-long-context-prompt-family",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini module-tap/routing capture v2 protocol validation",
            command=(
                "uv",
                "run",
                "ng-run-inkling2-module-tap-capture-v2",
                "--validate-protocol",
            ),
        ),
    ),
    "inkling2-neuron-head-taps": (
        Step(
            "payload-free Inkling-2-Mini neuron/head tap runtime and capture v3 tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_inkling2_module_tap_runtime_v3.py",
                "tests/test_inkling2_module_tap_capture_v3.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini neuron/head tap capture v3 protocol validation",
            command=(
                "uv",
                "run",
                "ng-run-inkling2-module-tap-capture-v3",
                "--validate-protocol",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini position-stratified capture v4 protocol validation",
            command=(
                "uv",
                "run",
                "ng-run-inkling2-module-tap-capture-v4",
                "--validate-protocol",
            ),
        ),
    ),
    "inkling2-neuron-head-taps-v4": (
        Step(
            "payload-free Inkling-2-Mini position-stratified capture v4 runtime, capture, OFS stream, and governance tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_inkling2_module_tap_runtime_v4.py",
                "tests/test_inkling2_module_tap_capture_v4.py",
                "tests/test_inkling2_ofs_event_stream.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini position-stratified capture v4 protocol validation",
            command=(
                "uv",
                "run",
                "ng-run-inkling2-module-tap-capture-v4",
                "--validate-protocol",
            ),
        ),
    ),
    "inkling2-module-taps": (
        Step(
            "payload-free Inkling-2-Mini module-tap runtime, capture, and diagnostics tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_inkling2_module_tap_runtime.py",
                "tests/test_inkling2_module_tap_capture.py",
                "tests/test_inkling2_module_tap_diagnostics.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
    ),
    "inkling2-model-atlas-capture-v2": (
        Step(
            "payload-free Inkling-2-Mini full-model capture v2 tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_inkling2_model_atlas_capture_v2.py",
                "tests/test_neural_atlas_inkling2_model_atlas_v2.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini full-model capture v2 protocol validation",
            command=(
                "uv",
                "run",
                "ng-run-inkling2-model-atlas-capture-v2",
                "--validate-protocol",
            ),
        ),
    ),
    "inkling2-model-atlas-capture": (
        Step(
            "payload-free Inkling-2-Mini full-model capture tests",
            command=(
                "uv",
                "run",
                "pytest",
                "tests/test_inkling2_model_atlas_capture.py",
                "tests/test_inkling2_experiment_runner.py",
                "tests/test_project_governance.py",
                "tests/test_validate_stage.py",
                "-q",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini full-model capture protocol validation",
            command=(
                "uv",
                "run",
                "ng-run-inkling2-model-atlas-capture",
                "--validate-protocol",
            ),
        ),
    ),
    "prompt-fixtures": (
        Step("prompt-set fixture contracts", command=("uv", "run", "ng-validate-prompt-set", "--all")),
    ),
    "core": (
        Step("python test suite", command=("uv", "run", "pytest", "-q")),
        Step("prompt-set fixture contracts", command=("uv", "run", "ng-validate-prompt-set", "--all")),
    ),
    "synthetic": (
        Step("synthetic metric gate", command=("uv", "run", "ng-synthetic-experiment-summary")),
        Step("synthetic topology gate", command=("uv", "run", "ng-synthetic-topology-summary")),
        Step("synthetic sensitivity gate", command=("uv", "run", "ng-synthetic-sensitivity-summary")),
        Step(
            "canonical SNO metric adapter fixture",
            command=(
                "uv",
                "run",
                "ng-validate-sno-metric-adapter",
                "--adapter",
                "tests/fixtures/sno_metric_adapter/valid_model_facing_adapter_v0.json",
            ),
        ),
        Step(
            "cyclic summary SNO metric adapter bridge",
            command=(
                "uv",
                "run",
                "ng-build-sno-metric-adapter-from-cyclic",
                "--cyclic-summary",
                "tests/fixtures/sno_metric_adapter/cyclic_bridge_source_v0.json",
                "--metric-bundle-manifest",
                "tests/fixtures/sno_metric_adapter/cyclic_metric_bundle_manifest_v0.json",
                "--prompt-set-id",
                "weekdays_v0",
                "--output",
                "/tmp/ng-cyclic-sno-metric-adapter.json",
            ),
        ),
        Step(
            "cyclic SNO metric adapter package",
            command=(
                "uv",
                "run",
                "ng-cyclic-sno-metric-adapter-package",
                "--metric-bundle",
                "tests/fixtures/sno_metric_adapter/cyclic_bridge_source_v0.json",
                "--metric-bundle-manifest",
                "tests/fixtures/sno_metric_adapter/cyclic_metric_bundle_manifest_v0.json",
                "--prompt-set",
                "weekdays_v0",
                "--output-dir",
                "/tmp/ng-cyclic-sno-metric-adapter-package",
            ),
        ),
        Step(
            "cyclic SNO metric adapter package validation",
            command=(
                "uv",
                "run",
                "ng-validate-cyclic-sno-metric-adapter-package",
                "--package-dir",
                "/tmp/ng-cyclic-sno-metric-adapter-package",
            ),
        ),
    ),
    "no-model": (
        Step("python test suite", command=("uv", "run", "pytest", "-q")),
        Step("prompt-set fixture contracts", command=("uv", "run", "ng-validate-prompt-set", "--all")),
        Step(
            "known-geometry preregistration contract",
            command=(
                "uv",
                "run",
                "ng-validate-known-geometry-protocol",
                "--protocol",
                "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
                "--formal-metric-protocol",
                "protocols/metric_contracts/sno_formal_metrics_v1.json",
            ),
        ),
        Step(
            "known-geometry deterministic generator validation",
            command=(
                "uv",
                "run",
                "ng-validate-known-geometry-generator-validation",
                "--repo-root",
                ".",
                "--protocol",
                "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json",
                "--formal-metric-protocol",
                "protocols/metric_contracts/sno_formal_metrics_v1.json",
            ),
        ),
        Step(
            "known-geometry pre-calibration analysis specification",
            command=(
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
            ),
        ),
        Step(
            "known-geometry calibration-lock deterministic validation",
            command=(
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
            ),
        ),
        Step(
            "known-geometry primary-evaluator preflight",
            command=(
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
            ),
        ),
        Step(
            "known-geometry v2 redesign contract",
            command=(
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
            ),
        ),
        Step(
            "known-geometry v2 development-plan preflight",
            command=(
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
            ),
        ),
        Step(
            "known-geometry v2 development-runner preflight",
            command=(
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
            ),
        ),
        Step(
            "known-geometry v2 calibration and held-out preregistration",
            command=(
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
            ),
        ),
        Step(
            "known-geometry v2 calibration-runner preflight",
            command=(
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
            ),
        ),
        Step(
            "known-geometry v2 primary-evaluator payload-free preflight",
            command=(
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
            ),
        ),
        Step(
            "known-geometry v2 replication-evaluator payload-free preflight",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G model-entry preregistration",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G payload-free deterministic generator",
            command=(
                "uv",
                "run",
                "ng-validate-known-geometry-stage2g-generator",
                "--repo-root",
                ".",
                "--generator-spec",
                "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json",
                "--preregistration",
                "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json",
            ),
        ),
        Step(
            "known-geometry Stage 2G payload-free premeasurement analysis specification",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G payload-free training/calibration runner preflight",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 payload-free redesign contract",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 payload-free deterministic generator",
            command=(
                "uv",
                "run",
                "ng-validate-known-geometry-stage2g-v2-generator",
                "--repo-root",
                ".",
                "--generator-spec",
                "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json",
                "--redesign-spec",
                "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json",
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 payload-free premeasurement analysis specification",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 payload-free development execution plan",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 guarded development-runner preflight",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v2 payload-free operational-failure review",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 payload-free successor contract",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 payload-free generator",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 payload-free analysis",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 payload-free development plan",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 guarded development-runner preflight",
            command=(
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
            ),
        ),
        Step(
            "known-geometry Stage 2G v3 payload-free development-failure review",
            command=(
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
            ),
        ),
        Step(
            "payload-free 410M-versus-12B capacity-jump preregistration",
            command=(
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
            ),
        ),
        Step(
            "payload-free capacity-jump analysis-and-runner contract",
            command=(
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
            ),
        ),
        Step(
            "payload-free capacity-jump cell-universe amendment",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-cell-universe-amendment",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free capacity-jump asset-binding contract",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-asset-binding",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "synthetic-only capacity-jump guarded-runner preflight",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-runner",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "static capacity-jump resource-readiness amendment",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-resource-readiness",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "synthetic-only capacity-jump load-calibrator conformance",
            command=(
                "uv",
                "run",
                "ng-validate-capacity-jump-load-calibrator",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "guarded llama.cpp tomography adapter runner preflight",
            command=(
                "uv",
                "run",
                "ng-validate-llama-cpp-tomography-adapter-runner",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free reference-capture remediation contract",
            command=(
                "uv",
                "run",
                "ng-validate-reference-capture-remediation",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free Pythia-70M reference-capture v2 runner preflight",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-reference-capture-v2",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free Pythia-70M reference-capture v2 failure review",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-reference-capture-v2-failure-review",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free Pythia-70M finiteness-canary preflight",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-finiteness-canary",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free Pythia-70M finiteness-canary failure review",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-finiteness-canary-failure-review",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free Pythia-70M reference-capture v3 contract",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-reference-capture-v3-contract",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free Pythia-70M reference-capture v3 runner preflight",
            command=(
                "uv",
                "run",
                "ng-validate-pythia70m-reference-capture-v3-runner",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini model catalog validator",
            command=("uv", "run", "ng-validate-inkling2-model-catalog"),
        ),
        Step(
            "payload-free Inkling-2-Mini full-model capture protocol validation",
            command=(
                "uv",
                "run",
                "ng-run-inkling2-model-atlas-capture",
                "--validate-protocol",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini long-context prompt family validator",
            command=(
                "uv",
                "run",
                "ng-validate-inkling2-long-context-prompt-family",
                "--repo-root",
                ".",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini module-tap/routing capture v2 protocol validation",
            command=(
                "uv",
                "run",
                "ng-run-inkling2-module-tap-capture-v2",
                "--validate-protocol",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini neuron/head tap capture v3 protocol validation",
            command=(
                "uv",
                "run",
                "ng-run-inkling2-module-tap-capture-v3",
                "--validate-protocol",
            ),
        ),
        Step(
            "payload-free Inkling-2-Mini position-stratified capture v4 protocol validation",
            command=(
                "uv",
                "run",
                "ng-run-inkling2-module-tap-capture-v4",
                "--validate-protocol",
            ),
        ),
        Step("project governance contracts", command=("uv", "run", "ng-validate-project-governance", "--repo-root", ".")),
        Step("diff whitespace", command=("git", "diff", "--check")),
        Step("docs local-link scan", check="docs_link_scan"),
        Step("docs secret-marker scan", check="docs_secret_scan"),
        Step("docs placeholder-marker scan", check="docs_placeholder_scan"),
    ),
}

# Private sibling repositories are not implicitly available on CI runners.
# Keep every repository-local no-model check, and move only the four explicit
# cross-repository suites behind a separately authenticated checkout.
STAGES["no-model-repo-local"] = (
    Step(
        "repository-local python test suite",
        command=(
            "uv",
            "run",
            "pytest",
            "-q",
            "--ignore=tests/test_system_resonance_g4_conformance.py",
            "--ignore=tests/test_system_resonance_g5_localization.py",
            "--ignore=tests/test_system_resonance_g5_execution.py",
            "--ignore=tests/test_system_resonance_model_snapshot_attestation.py",
        ),
    ),
    *STAGES["no-model"][1:],
)


def format_step(step: Step) -> str:
    if step.command is not None:
        return " ".join(step.command)
    return f"internal:{step.check}"


def run_step(step: Step, *, repo_root: Path, dry_run: bool) -> None:
    print(f"==> {step.name}: {format_step(step)}")
    if dry_run:
        return
    if step.command is not None:
        subprocess.run(step.command, cwd=repo_root, check=True)
        return
    if step.check is None or step.check not in CHECKS:
        raise RuntimeError(f"unknown internal validation check: {step.check}")
    CHECKS[step.check](repo_root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run named validation stages from the neural-geometry validation contract.")
    parser.add_argument("stage", nargs="*", choices=sorted(STAGES), help="Validation stage(s) to run.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(), help="Repository root. Defaults to current directory.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands/checks without executing them.")
    parser.add_argument("--list", action="store_true", help="List stages and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    if args.list:
        for stage_name, steps in sorted(STAGES.items()):
            print(stage_name)
            for step in steps:
                print(f"  - {step.name}: {format_step(step)}")
        return 0
    stages = list(args.stage or ["docs"])
    for stage_name in stages:
        print(f"## validation stage: {stage_name}")
        for step in STAGES[stage_name]:
            run_step(step, repo_root=repo_root, dry_run=bool(args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
