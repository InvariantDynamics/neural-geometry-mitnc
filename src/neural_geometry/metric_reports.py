from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, cast

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.sno_metrics import build_canonical_sno_metrics, validate_canonical_sno_metrics
from neural_geometry.structure_recovery import pair_values_from_matrix, spearman_correlation
from neural_geometry.synthetic_fixtures import FixtureKind, build_fixture
from neural_geometry.topology_reports import build_topology_report

DEFAULT_SYNTHETIC_SUITE: tuple[tuple[FixtureKind, int, bool], ...] = (
    ("circle", 8, True),
    ("line", 8, True),
    ("tree", 7, True),
    ("destructive_projection", 8, False),
)
DEFAULT_SENSITIVITY_COUNTS: dict[FixtureKind, tuple[int, ...]] = {
    "circle": (8, 12, 16),
    "line": (8, 12, 16),
    "tree": (7, 15),
    "destructive_projection": (8, 12, 16),
}


def stable_report_id(*parts: object, prefix: str) -> str:
    payload = json.dumps(list(parts), separators=(",", ":"), sort_keys=True)
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def fit_scale(source_distances: list[float], target_distances: list[float]) -> float:
    denominator = sum(value * value for value in source_distances)
    if denominator == 0.0:
        return 0.0
    return sum(source * target for source, target in zip(source_distances, target_distances)) / denominator


def projection_shadow(
    expected_distances: list[float], observed_distances: list[float], *, epsilon: float = 1e-9
) -> dict[str, float]:
    if len(expected_distances) != len(observed_distances) or not expected_distances:
        raise ValueError("Projection Shadow requires non-empty equal-length distance vectors")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    scale = fit_scale(observed_distances, expected_distances)
    residuals = [
        abs(expected - (scale * observed)) / (expected + epsilon)
        for expected, observed in zip(expected_distances, observed_distances)
        if expected > 0.0
    ]
    if not residuals:
        raise ValueError("Projection Shadow requires at least one non-zero expected distance")
    return {
        "value": sum(residuals) / len(residuals),
        "scale_fit": scale,
        "max_relative_error": max(residuals),
    }


def build_metric_report(
    fixture_report: dict[str, Any], *, shadow_threshold: float = 0.35, correlation_threshold: float = 0.9
) -> dict[str, Any]:
    expected_distances = pair_values_from_matrix(fixture_report["expected_graph_distance_matrix"])
    observed_distances = pair_values_from_matrix(fixture_report["distance_matrix"])
    shadow = projection_shadow(expected_distances, observed_distances)
    correlation = spearman_correlation(observed_distances, expected_distances)
    topology_report = build_topology_report(fixture_report)
    topology_preserved = bool(topology_report["gate"]["passed"])
    canonical_metrics = build_canonical_sno_metrics(
        projection_shadow_error=shadow["value"],
        scale_fit=shadow["scale_fit"],
        max_projection_relative_error=shadow["max_relative_error"],
        expected_distances=expected_distances,
        observed_distances=observed_distances,
        distance_correlation=correlation,
        topology_preserved=topology_preserved,
    )
    passed = shadow["value"] <= shadow_threshold and correlation >= correlation_threshold
    frame = fixture_report["observer_frame"]
    frame_id = stable_report_id(fixture_report["fixture_id"], frame, prefix="frame")
    report_id = stable_report_id(fixture_report["fixture_id"], shadow["value"], correlation, prefix="metric_report")
    return {
        "schema_version": "sno.metric_report.v0",
        "metric_report_id": report_id,
        "frame_id": frame_id,
        "input_fixture_id": fixture_report["fixture_id"],
        "evidence_class": "SYNTHETIC_METRIC_SANITY",
        "observer_frame": frame,
        "metric_definition": "Canonical SNO Metrics v0 over pairwise synthetic fixture distances",
        "canonical_metrics": canonical_metrics,
        "projection_shadow": {
            "value": shadow["value"],
            "alias_of": "canonical_metrics.metrics.PSE",
            "scale_fit": shadow["scale_fit"],
            "max_relative_error": shadow["max_relative_error"],
            "threshold": shadow_threshold,
        },
        "distance_correlation": {
            "spearman": correlation,
            "threshold": correlation_threshold,
        },
        "topology_preservation": {
            "preserved": topology_preserved,
            "topology_report_id": topology_report["topology_report_id"],
            "adapter": topology_report["adapter"]["name"],
        },
        "gate": {
            "name": "SYNTHETIC_PROJECTION_SHADOW_SANITY",
            "passed": passed,
            "criterion": "projection_shadow.value <= threshold and distance_correlation.spearman >= threshold",
        },
        "limitations": [
            "synthetic metric sanity report only; not model evidence",
            "scale fitting is used so this report checks shape preservation rather than absolute units",
            "does not validate Projection Shadow on model activations, topology recovery, H1/H2, or steering",
            *fixture_report.get("limitations", []),
        ],
    }


def load_fixture_report(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def build_synthetic_experiment_summary(*, seed: int = 0) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    passed = True
    for fixture_kind, count, expected_gate in DEFAULT_SYNTHETIC_SUITE:
        fixture = build_fixture(fixture_kind, count=count, seed=seed)
        metric_report = build_metric_report(fixture)
        actual_gate = bool(metric_report["gate"]["passed"])
        case_passed = actual_gate is expected_gate
        passed = passed and case_passed
        cases.append(
            {
                "fixture_kind": fixture_kind,
                "fixture_id": fixture["fixture_id"],
                "metric_report_id": metric_report["metric_report_id"],
                "expected_gate_passed": expected_gate,
                "actual_gate_passed": actual_gate,
                "case_passed": case_passed,
                "canonical_metrics": metric_report["canonical_metrics"],
                "projection_shadow": metric_report["projection_shadow"],
                "distance_correlation": metric_report["distance_correlation"],
                "topology_preservation": metric_report["topology_preservation"],
            }
        )
    return {
        "schema_version": "sno.synthetic_experiment_summary.v0",
        "suite_id": "synthetic_projection_shadow_sanity_v0",
        "evidence_class": "SYNTHETIC_METRIC_SANITY",
        "seed": seed,
        "passed": passed,
        "case_count": len(cases),
        "cases": cases,
        "gate": {
            "name": "SYNTHETIC_EXPERIMENT_GATE",
            "passed": passed,
            "criterion": "circle, line, and tree pass while destructive_projection fails",
        },
        "limitations": [
            "synthetic experiment summary only; not model evidence",
            "checks metric plumbing and control behavior before model activation experiments",
            "does not validate H1/H2, topology recovery, behavior alignment, or steering",
        ],
    }


def expected_gate_for_fixture(fixture_kind: FixtureKind) -> bool:
    return fixture_kind != "destructive_projection"


def parse_seed_list(seed_text: str) -> tuple[int, ...]:
    seeds = tuple(int(value.strip()) for value in seed_text.split(",") if value.strip())
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


def build_synthetic_sensitivity_summary(*, seeds: tuple[int, ...] = (0, 1)) -> dict[str, Any]:
    conditions: list[dict[str, Any]] = []
    passed = True
    for seed in seeds:
        for fixture_kind, counts in DEFAULT_SENSITIVITY_COUNTS.items():
            for count in counts:
                fixture = build_fixture(fixture_kind, count=count, seed=seed)
                metric_report = build_metric_report(fixture)
                expected_gate = expected_gate_for_fixture(fixture_kind)
                actual_gate = bool(metric_report["gate"]["passed"])
                condition_passed = actual_gate is expected_gate
                passed = passed and condition_passed
                conditions.append(
                    {
                        "fixture_kind": fixture_kind,
                        "count": count,
                        "seed": seed,
                        "fixture_id": fixture["fixture_id"],
                        "metric_report_id": metric_report["metric_report_id"],
                        "expected_gate_passed": expected_gate,
                        "actual_gate_passed": actual_gate,
                        "condition_passed": condition_passed,
                        "canonical_metrics": metric_report["canonical_metrics"],
                        "projection_shadow": metric_report["projection_shadow"],
                        "distance_correlation": metric_report["distance_correlation"],
                        "topology_preservation": metric_report["topology_preservation"],
                    }
                )
    return {
        "schema_version": "sno.synthetic_sensitivity_summary.v0",
        "suite_id": "synthetic_projection_shadow_sensitivity_v0",
        "evidence_class": "SYNTHETIC_METRIC_SANITY",
        "seeds": list(seeds),
        "passed": passed,
        "condition_count": len(conditions),
        "conditions": conditions,
        "gate": {
            "name": "SYNTHETIC_SENSITIVITY_GATE",
            "passed": passed,
            "criterion": "all preserving fixtures pass and every destructive_projection control fails across declared counts and seeds",
        },
        "limitations": [
            "synthetic sensitivity summary only; not model evidence",
            "seed changes currently exercise deterministic report identity rather than stochastic fixture generation",
            "condition table is required; aggregate pass is not a standalone scientific claim",
            "does not validate H1/H2, topology recovery, behavior alignment, or steering",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate synthetic SNO metric sanity reports.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Synthetic fixture report JSON path.")
    source.add_argument("--fixture", choices=["circle", "line", "tree", "destructive_projection"])
    parser.add_argument("--count", type=int, default=8, help="Point count when using --fixture.")
    parser.add_argument("--seed", type=int, default=0, help="Seed when using --fixture.")
    parser.add_argument("--shadow-threshold", type=float, default=0.35)
    parser.add_argument("--correlation-threshold", type=float, default=0.9)
    parser.add_argument("--output", help="Optional output JSON path. Writes to stdout when omitted.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    fixture_report = load_fixture_report(Path(args.input)) if args.input else build_fixture(args.fixture, count=args.count, seed=args.seed)
    report = build_metric_report(
        fixture_report, shadow_threshold=args.shadow_threshold, correlation_threshold=args.correlation_threshold
    )
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(payload + "\n")
    else:
        print(payload)


def summary_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize deterministic synthetic SNO experiment sanity gates.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="Optional output JSON path. Writes to stdout when omitted.")
    args = parser.parse_args(argv)
    report = build_synthetic_experiment_summary(seed=args.seed)
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(payload + "\n")
    else:
        print(payload)


def sensitivity_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize synthetic SNO sensitivity sanity gates.")
    parser.add_argument("--seeds", default="0,1", help="Comma-separated deterministic seed list.")
    parser.add_argument("--output", help="Optional output JSON path. Writes to stdout when omitted.")
    args = parser.parse_args(argv)
    report = build_synthetic_sensitivity_summary(seeds=parse_seed_list(args.seeds))
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(payload + "\n")
    else:
        print(payload)


def build_synthetic_report_package(summary: dict[str, Any]) -> dict[str, Any]:
    package_id = stable_report_id(summary["suite_id"], summary["seed"], summary["passed"], prefix="report_package")
    return {
        "schema_version": "sno.report_package.v0",
        "report_package_id": package_id,
        "title": "Synthetic Projection Shadow Sanity Report",
        "evidence_class": "SYNTHETIC_METRIC_SANITY",
        "claim_classification": "synthetic_metric_sanity_only",
        "source_summary": summary,
        "reproducibility": {
            "command": "uv run ng-synthetic-report-package",
            "seed": summary["seed"],
        },
        "failure_taxonomy": {
            "positive_fixture_failed": "circle, line, or tree did not pass the synthetic metric gate",
            "negative_control_passed": "destructive_projection passed when it should fail",
            "report_generation_failed": "report package could not be rendered from the machine-readable summary",
        },
        "limitations": [
            "synthetic report package only; not model evidence",
            "intended to verify report wiring before model activation experiments",
            "does not validate H1/H2, topology recovery, behavior alignment, or steering",
            *summary.get("limitations", []),
        ],
    }


def build_synthetic_sensitivity_report_package(summary: dict[str, Any]) -> dict[str, Any]:
    package_id = stable_report_id(
        summary["suite_id"], summary["seeds"], summary["condition_count"], summary["passed"], prefix="sensitivity_report_package"
    )
    return {
        "schema_version": "sno.report_package.v0",
        "report_package_id": package_id,
        "report_kind": "synthetic_sensitivity",
        "title": "Synthetic Projection Shadow Sensitivity Report",
        "evidence_class": "SYNTHETIC_METRIC_SANITY",
        "claim_classification": "synthetic_metric_sanity_only",
        "source_summary": summary,
        "reproducibility": {
            "command": "uv run ng-synthetic-sensitivity-report-package",
            "seeds": summary["seeds"],
        },
        "failure_taxonomy": {
            "missing_condition": "declared count/seed/fixture condition is absent from the sensitivity table",
            "positive_fixture_failed": "circle, line, or tree did not pass the synthetic metric gate",
            "negative_control_passed": "destructive_projection passed when it should fail",
            "aggregate_only_claim": "report states an aggregate result without the condition table",
            "report_generation_failed": "report package could not be rendered from the machine-readable sensitivity summary",
        },
        "limitations": [
            "synthetic sensitivity report package only; not model evidence",
            "condition rows are required; aggregate pass is not a standalone scientific claim",
            "intended to verify report wiring before model activation experiments",
            "does not validate H1/H2, topology recovery, behavior alignment, or steering",
            *summary.get("limitations", []),
        ],
    }


def render_synthetic_report_markdown(package: dict[str, Any]) -> str:
    summary = package["source_summary"]
    lines = [
        f"# {package['title']}",
        "",
        "## Claim Classification",
        "",
        package["claim_classification"],
        "",
        "## Evidence Class",
        "",
        package["evidence_class"],
        "",
        "## Gate",
        "",
        f"- Suite: `{summary['suite_id']}`",
        f"- Passed: `{str(summary['passed']).lower()}`",
        f"- Criterion: {summary['gate']['criterion']}",
        "",
        "## Cases",
        "",
        "| Fixture | Expected Gate | Actual Gate | Case Passed | PSE | PS | SO | LGD | LGDisc | Spearman | Topology Preserved |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for case in summary["cases"]:
        metrics = case["canonical_metrics"]["metrics"]
        lines.append(
            "| "
            f"{case['fixture_kind']} | "
            f"{str(case['expected_gate_passed']).lower()} | "
            f"{str(case['actual_gate_passed']).lower()} | "
            f"{str(case['case_passed']).lower()} | "
            f"{metrics['PSE']['value']:.6f} | "
            f"{metrics['PS']['value']:.6f} | "
            f"{metrics['SO']['value']:.6f} | "
            f"{metrics['LGD']['value']:.6f} | "
            f"{metrics['LGDisc']['value']:.6f} | "
            f"{case['distance_correlation']['spearman']:.6f} | "
            f"{str(case['topology_preservation']['preserved']).lower()} |"
        )
    lines.extend(["", "## Failure Taxonomy", ""])
    for name, description in package["failure_taxonomy"].items():
        lines.append(f"- `{name}`: {description}")
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Command: `{package['reproducibility']['command']}`",
            f"- Seed: `{package['reproducibility']['seed']}`",
            "",
            "## Limitations",
            "",
        ]
    )
    for limitation in package["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def render_synthetic_sensitivity_report_markdown(package: dict[str, Any]) -> str:
    summary = package["source_summary"]
    lines = [
        f"# {package['title']}",
        "",
        "## Claim Classification",
        "",
        package["claim_classification"],
        "",
        "## Evidence Class",
        "",
        package["evidence_class"],
        "",
        "## Gate",
        "",
        f"- Suite: `{summary['suite_id']}`",
        f"- Passed: `{str(summary['passed']).lower()}`",
        f"- Condition Count: `{summary['condition_count']}`",
        f"- Criterion: {summary['gate']['criterion']}",
        "",
        "## Conditions",
        "",
        "| Fixture | Count | Seed | Expected Gate | Actual Gate | Condition Passed | PSE | PS | SO | LGD | LGDisc | Spearman | Topology Preserved |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for condition in summary["conditions"]:
        metrics = condition["canonical_metrics"]["metrics"]
        lines.append(
            "| "
            f"{condition['fixture_kind']} | "
            f"{condition['count']} | "
            f"{condition['seed']} | "
            f"{str(condition['expected_gate_passed']).lower()} | "
            f"{str(condition['actual_gate_passed']).lower()} | "
            f"{str(condition['condition_passed']).lower()} | "
            f"{metrics['PSE']['value']:.6f} | "
            f"{metrics['PS']['value']:.6f} | "
            f"{metrics['SO']['value']:.6f} | "
            f"{metrics['LGD']['value']:.6f} | "
            f"{metrics['LGDisc']['value']:.6f} | "
            f"{condition['distance_correlation']['spearman']:.6f} | "
            f"{str(condition['topology_preservation']['preserved']).lower()} |"
        )
    lines.extend(["", "## Failure Taxonomy", ""])
    for name, description in package["failure_taxonomy"].items():
        lines.append(f"- `{name}`: {description}")
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Command: `{package['reproducibility']['command']}`",
            f"- Seeds: `{','.join(str(seed) for seed in package['reproducibility']['seeds'])}`",
            "",
            "## Limitations",
            "",
        ]
    )
    for limitation in package["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def write_report_package(package: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    markdown_path = output_dir / "report.md"
    json_path.write_text(json.dumps(package, indent=2, sort_keys=True) + "\n")
    markdown_path.write_text(render_synthetic_report_markdown(package))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def write_sensitivity_report_package(package: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    markdown_path = output_dir / "report.md"
    json_path.write_text(json.dumps(package, indent=2, sort_keys=True) + "\n")
    markdown_path.write_text(render_synthetic_sensitivity_report_markdown(package))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def load_report_package(report_dir: Path) -> tuple[dict[str, Any], str]:
    json_path = report_dir / "report.json"
    markdown_path = report_dir / "report.md"
    if not json_path.exists():
        raise ValueError(f"missing report.json in {report_dir}")
    if not markdown_path.exists():
        raise ValueError(f"missing report.md in {report_dir}")
    payload = json.loads(json_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("report.json must contain a JSON object")
    return payload, markdown_path.read_text()


def validate_report_package(report_dir: Path) -> dict[str, Any]:
    package, markdown = load_report_package(report_dir)
    if package.get("schema_version") != "sno.report_package.v0":
        raise ValueError("report package schema_version must be sno.report_package.v0")
    if package.get("evidence_class") != "SYNTHETIC_METRIC_SANITY":
        raise ValueError("report package evidence_class must be SYNTHETIC_METRIC_SANITY")
    if package.get("claim_classification") != "synthetic_metric_sanity_only":
        raise ValueError("report package claim_classification must be synthetic_metric_sanity_only")
    summary = package.get("source_summary")
    if not isinstance(summary, dict):
        raise ValueError("report package source_summary must be an object")
    if summary.get("passed") is not True:
        raise ValueError("source_summary must have passed=true")
    cases = summary.get("cases")
    if not isinstance(cases, list):
        raise ValueError("source_summary.cases must be a list")
    destructive_cases = [case for case in cases if isinstance(case, dict) and case.get("fixture_kind") == "destructive_projection"]
    if len(destructive_cases) != 1:
        raise ValueError("source_summary must include exactly one destructive_projection case")
    destructive = destructive_cases[0]
    if destructive.get("expected_gate_passed") is not False or destructive.get("actual_gate_passed") is not False:
        raise ValueError("destructive_projection must be expected to fail and must actually fail")
    if destructive.get("case_passed") is not True:
        raise ValueError("destructive_projection case must pass the negative-control expectation")
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("source_summary.cases must contain objects")
        raw_fixture_kind = case.get("fixture_kind")
        if raw_fixture_kind not in {fixture_kind for fixture_kind, _, _ in DEFAULT_SYNTHETIC_SUITE}:
            raise ValueError("source_summary.cases contain an unsupported fixture_kind")
        expected_gate = raw_fixture_kind != "destructive_projection"
        if case.get("expected_gate_passed") is not expected_gate:
            raise ValueError(f"{raw_fixture_kind} case has wrong expected gate")
        if case.get("actual_gate_passed") is not expected_gate:
            raise ValueError(f"{raw_fixture_kind} case has wrong actual gate")
        if case.get("case_passed") is not True:
            raise ValueError(f"{raw_fixture_kind} case did not pass expectation")
        canonical = case.get("canonical_metrics")
        if not isinstance(canonical, dict):
            raise ValueError("source_summary.cases must include canonical_metrics")
        validate_canonical_sno_metrics(canonical)
    required_sections = [
        "## Gate",
        "## Cases",
        "## Failure Taxonomy",
        "## Reproducibility",
        "## Limitations",
    ]
    for section in required_sections:
        if section not in markdown:
            raise ValueError(f"report.md is missing section: {section}")
    if "| Fixture | Expected Gate | Actual Gate | Case Passed | PSE | PS | SO | LGD | LGDisc | Spearman | Topology Preserved |" not in markdown:
        raise ValueError("report.md must include a canonical SNO metric case table")
    for limitation in package.get("limitations", []):
        if not isinstance(limitation, str) or not limitation:
            raise ValueError("report package limitations must be non-empty strings")
        if limitation not in markdown:
            raise ValueError(f"report.md is missing limitation: {limitation}")
    return {
        "schema_version": "sno.report_package_validation.v0",
        "report_dir": str(report_dir),
        "report_package_id": package.get("report_package_id"),
        "case_count": len(cases),
        "valid": True,
    }


def expected_sensitivity_conditions(seeds: list[int]) -> set[tuple[FixtureKind, int, int]]:
    return {
        (fixture_kind, count, seed)
        for seed in seeds
        for fixture_kind, counts in DEFAULT_SENSITIVITY_COUNTS.items()
        for count in counts
    }


def validate_sensitivity_report_package(report_dir: Path) -> dict[str, Any]:
    package, markdown = load_report_package(report_dir)
    if package.get("schema_version") != "sno.report_package.v0":
        raise ValueError("report package schema_version must be sno.report_package.v0")
    if package.get("report_kind") != "synthetic_sensitivity":
        raise ValueError("report package report_kind must be synthetic_sensitivity")
    if package.get("evidence_class") != "SYNTHETIC_METRIC_SANITY":
        raise ValueError("report package evidence_class must be SYNTHETIC_METRIC_SANITY")
    if package.get("claim_classification") != "synthetic_metric_sanity_only":
        raise ValueError("report package claim_classification must be synthetic_metric_sanity_only")
    summary = package.get("source_summary")
    if not isinstance(summary, dict):
        raise ValueError("report package source_summary must be an object")
    if summary.get("schema_version") != "sno.synthetic_sensitivity_summary.v0":
        raise ValueError("source_summary schema_version must be sno.synthetic_sensitivity_summary.v0")
    if summary.get("passed") is not True:
        raise ValueError("source_summary must have passed=true")
    seeds = summary.get("seeds")
    if not isinstance(seeds, list) or not seeds or not all(isinstance(seed, int) for seed in seeds):
        raise ValueError("source_summary.seeds must be a non-empty integer list")
    conditions = summary.get("conditions")
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("source_summary.conditions must be a non-empty list")
    expected_conditions = expected_sensitivity_conditions(seeds)
    actual_conditions: set[tuple[FixtureKind, int, int]] = set()
    for condition in conditions:
        if not isinstance(condition, dict):
            raise ValueError("source_summary.conditions must contain objects")
        raw_fixture_kind = condition.get("fixture_kind")
        count = condition.get("count")
        seed = condition.get("seed")
        if raw_fixture_kind not in DEFAULT_SENSITIVITY_COUNTS:
            raise ValueError("source_summary.conditions contain an unsupported fixture_kind")
        if not isinstance(count, int) or not isinstance(seed, int):
            raise ValueError("source_summary.conditions must include integer count and seed values")
        fixture_kind = cast(FixtureKind, raw_fixture_kind)
        actual_conditions.add((fixture_kind, count, seed))
        expected_gate = fixture_kind != "destructive_projection"
        if condition.get("expected_gate_passed") is not expected_gate:
            raise ValueError(f"{fixture_kind} condition has wrong expected gate")
        if condition.get("actual_gate_passed") is not expected_gate:
            raise ValueError(f"{fixture_kind} condition has wrong actual gate")
        if condition.get("condition_passed") is not True:
            raise ValueError(f"{fixture_kind} condition did not pass expectation")
        canonical = condition.get("canonical_metrics")
        if not isinstance(canonical, dict):
            raise ValueError(f"{fixture_kind} condition must include canonical_metrics")
        validate_canonical_sno_metrics(canonical)
    if actual_conditions != expected_conditions or len(conditions) != len(expected_conditions):
        raise ValueError("source_summary.conditions must include every declared count/seed/fixture condition exactly once")
    if summary.get("condition_count") != len(conditions):
        raise ValueError("source_summary.condition_count must match conditions length")
    required_sections = [
        "## Gate",
        "## Conditions",
        "## Failure Taxonomy",
        "## Reproducibility",
        "## Limitations",
    ]
    for section in required_sections:
        if section not in markdown:
            raise ValueError(f"report.md is missing section: {section}")
    if "| Fixture | Count | Seed | Expected Gate | Actual Gate | Condition Passed | PSE | PS | SO | LGD | LGDisc | Spearman | Topology Preserved |" not in markdown:
        raise ValueError("report.md must include a canonical SNO metric condition table")
    for limitation in package.get("limitations", []):
        if not isinstance(limitation, str) or not limitation:
            raise ValueError("report package limitations must be non-empty strings")
        if limitation not in markdown:
            raise ValueError(f"report.md is missing limitation: {limitation}")
    return {
        "schema_version": "sno.sensitivity_report_package_validation.v0",
        "report_dir": str(report_dir),
        "report_package_id": package.get("report_package_id"),
        "condition_count": len(conditions),
        "valid": True,
    }


def report_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render the synthetic SNO report package.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True, help="Directory for report.json and report.md.")
    args = parser.parse_args(argv)
    summary = build_synthetic_experiment_summary(seed=args.seed)
    package = build_synthetic_report_package(summary)
    paths = write_report_package(package, Path(args.output_dir))
    print(json.dumps({"schema_version": "sno.report_package_write.v0", "paths": paths}, indent=2, sort_keys=True))


def sensitivity_report_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render the synthetic SNO sensitivity report package.")
    parser.add_argument("--seeds", default="0,1", help="Comma-separated deterministic seed list.")
    parser.add_argument("--output-dir", required=True, help="Directory for report.json and report.md.")
    args = parser.parse_args(argv)
    summary = build_synthetic_sensitivity_summary(seeds=parse_seed_list(args.seeds))
    package = build_synthetic_sensitivity_report_package(summary)
    paths = write_sensitivity_report_package(package, Path(args.output_dir))
    print(json.dumps({"schema_version": "sno.sensitivity_report_package_write.v0", "paths": paths}, indent=2, sort_keys=True))


def validate_report_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a synthetic SNO report package directory.")
    parser.add_argument("--report-dir", required=True, help="Directory containing report.json and report.md.")
    report = validate_report_package(Path(parser.parse_args(argv).report_dir))
    emit_validation_result(report)


def validate_sensitivity_report_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a synthetic SNO sensitivity report package directory.")
    parser.add_argument("--report-dir", required=True, help="Directory containing report.json and report.md.")
    report = validate_sensitivity_report_package(Path(parser.parse_args(argv).report_dir))
    emit_validation_result(report)


if __name__ == "__main__":
    main()
