from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.synthetic_fixtures import FixtureKind, build_fixture

DEFAULT_TOPOLOGY_SUITE: tuple[tuple[FixtureKind, int, bool], ...] = (
    ("circle", 8, True),
    ("line", 8, True),
    ("tree", 7, True),
    ("destructive_projection", 8, False),
)


def stable_topology_report_id(*parts: object, prefix: str) -> str:
    payload = json.dumps(list(parts), separators=(",", ":"), sort_keys=True)
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def validate_square_matrix(matrix: list[list[float]]) -> None:
    if not matrix:
        raise ValueError("topology adapter requires a non-empty distance matrix")
    width = len(matrix)
    if any(len(row) != width for row in matrix):
        raise ValueError("topology adapter requires a square distance matrix")


def inferred_edge_threshold(matrix: list[list[float]], *, multiplier: float = 1.1) -> float:
    validate_square_matrix(matrix)
    positive_distances = [matrix[left][right] for left in range(len(matrix)) for right in range(left + 1, len(matrix)) if matrix[left][right] > 0.0]
    if not positive_distances:
        raise ValueError("topology adapter requires at least one positive distance")
    return min(positive_distances) * multiplier


def threshold_edges(matrix: list[list[float]], threshold: float) -> list[tuple[int, int]]:
    validate_square_matrix(matrix)
    return [
        (left, right)
        for left in range(len(matrix))
        for right in range(left + 1, len(matrix))
        if matrix[left][right] <= threshold
    ]


def connected_components(node_count: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    adjacency: list[list[int]] = [[] for _ in range(node_count)]
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)

    seen: set[int] = set()
    components: list[list[int]] = []
    for node in range(node_count):
        if node in seen:
            continue
        stack = [node]
        component: list[int] = []
        seen.add(node)
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(sorted(component))
    return components


def graph_signature(node_count: int, edges: list[tuple[int, int]]) -> dict[str, Any]:
    degrees = [0] * node_count
    for left, right in edges:
        degrees[left] += 1
        degrees[right] += 1
    components = connected_components(node_count, edges)
    component_count = len(components)
    edge_count = len(edges)
    cycle_rank = edge_count - node_count + component_count
    leaf_count = sum(1 for degree in degrees if degree == 1)
    branch_node_count = sum(1 for degree in degrees if degree > 2)
    max_degree = max(degrees) if degrees else 0
    sorted_degrees = sorted(degrees)
    return {
        "node_count": node_count,
        "edge_count": edge_count,
        "component_count": component_count,
        "component_sizes": sorted(len(component) for component in components),
        "cycle_rank": cycle_rank,
        "leaf_count": leaf_count,
        "branch_node_count": branch_node_count,
        "max_degree": max_degree,
        "degree_sequence": sorted_degrees,
        "topology_class": classify_signature(component_count, cycle_rank, leaf_count, branch_node_count, max_degree, sorted_degrees),
    }


def classify_signature(
    component_count: int,
    cycle_rank: int,
    leaf_count: int,
    branch_node_count: int,
    max_degree: int,
    degree_sequence: list[int],
) -> str:
    if component_count != 1:
        return "disconnected_graph"
    if cycle_rank == 1 and leaf_count == 0 and branch_node_count == 0 and all(degree == 2 for degree in degree_sequence):
        return "cycle_graph"
    if cycle_rank == 0 and leaf_count == 2 and branch_node_count == 0 and max_degree <= 2:
        return "path_graph"
    if cycle_rank == 0 and branch_node_count > 0:
        return "tree_graph"
    if cycle_rank == 0:
        return "acyclic_graph"
    return "general_graph"


def signatures_match(expected: dict[str, Any], observed: dict[str, Any]) -> bool:
    return all(
        expected[field] == observed[field]
        for field in (
            "component_count",
            "cycle_rank",
            "leaf_count",
            "branch_node_count",
            "max_degree",
            "degree_sequence",
            "topology_class",
        )
    )


def build_topology_report(fixture_report: dict[str, Any], *, threshold_multiplier: float = 1.1) -> dict[str, Any]:
    expected_matrix = fixture_report["expected_graph_distance_matrix"]
    observed_matrix = fixture_report["distance_matrix"]
    expected_edges = threshold_edges(expected_matrix, 1.0)
    observed_threshold = inferred_edge_threshold(observed_matrix, multiplier=threshold_multiplier)
    observed_edges = threshold_edges(observed_matrix, observed_threshold)
    expected_signature = graph_signature(len(expected_matrix), expected_edges)
    observed_signature = graph_signature(len(observed_matrix), observed_edges)
    passed = signatures_match(expected_signature, observed_signature)
    report_id = stable_topology_report_id(
        fixture_report["fixture_id"], expected_signature, observed_signature, threshold_multiplier, prefix="topology_report"
    )
    return {
        "schema_version": "sno.synthetic_topology_report.v0",
        "topology_report_id": report_id,
        "input_fixture_id": fixture_report["fixture_id"],
        "fixture_kind": fixture_report["fixture_kind"],
        "evidence_class": "SYNTHETIC_TOPOLOGY_SANITY",
        "observer_frame": fixture_report["observer_frame"],
        "adapter": {
            "name": "threshold_graph_signature_v0",
            "threshold_rule": "observed edge threshold = minimum positive observed distance * threshold_multiplier; expected edge threshold = graph distance <= 1",
            "threshold_multiplier": threshold_multiplier,
        },
        "expected_topology": {
            "edge_threshold": 1.0,
            "edges": expected_edges,
            "signature": expected_signature,
        },
        "observed_topology": {
            "edge_threshold": observed_threshold,
            "edges": observed_edges,
            "signature": observed_signature,
        },
        "gate": {
            "name": "SYNTHETIC_TOPOLOGY_SIGNATURE_SANITY",
            "passed": passed,
            "criterion": "observed threshold-graph signature matches expected graph signature",
        },
        "limitations": [
            "synthetic topology sanity report only; not model evidence",
            "threshold-graph signatures are deterministic adapters, not persistent homology or validated topology recovery",
            "does not validate topology on model activations, H1/H2, behavior alignment, or steering",
            *fixture_report.get("limitations", []),
        ],
    }


def load_fixture_report(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def expected_topology_gate_for_fixture(fixture_kind: FixtureKind) -> bool:
    return fixture_kind != "destructive_projection"


def build_synthetic_topology_summary(*, seed: int = 0) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    passed = True
    for fixture_kind, count, expected_gate in DEFAULT_TOPOLOGY_SUITE:
        fixture = build_fixture(fixture_kind, count=count, seed=seed)
        topology_report = build_topology_report(fixture)
        actual_gate = bool(topology_report["gate"]["passed"])
        case_passed = actual_gate is expected_gate
        passed = passed and case_passed
        cases.append(
            {
                "fixture_kind": fixture_kind,
                "fixture_id": fixture["fixture_id"],
                "topology_report_id": topology_report["topology_report_id"],
                "expected_gate_passed": expected_gate,
                "actual_gate_passed": actual_gate,
                "case_passed": case_passed,
                "expected_topology_class": topology_report["expected_topology"]["signature"]["topology_class"],
                "observed_topology_class": topology_report["observed_topology"]["signature"]["topology_class"],
                "expected_signature": topology_report["expected_topology"]["signature"],
                "observed_signature": topology_report["observed_topology"]["signature"],
            }
        )
    return {
        "schema_version": "sno.synthetic_topology_summary.v0",
        "suite_id": "synthetic_threshold_graph_topology_sanity_v0",
        "evidence_class": "SYNTHETIC_TOPOLOGY_SANITY",
        "seed": seed,
        "passed": passed,
        "case_count": len(cases),
        "cases": cases,
        "gate": {
            "name": "SYNTHETIC_TOPOLOGY_SUMMARY_GATE",
            "passed": passed,
            "criterion": "circle, line, and tree signatures match while destructive_projection fails",
        },
        "limitations": [
            "synthetic topology summary only; not model evidence",
            "threshold-graph signatures are deterministic adapters, not persistent homology or validated topology recovery",
            "checks topology-report plumbing and control behavior before model activation experiments",
            "does not validate H1/H2, behavior alignment, or steering",
        ],
    }


def build_synthetic_topology_report_package(summary: dict[str, Any]) -> dict[str, Any]:
    package_id = stable_topology_report_id(summary["suite_id"], summary["seed"], summary["passed"], prefix="topology_report_package")
    return {
        "schema_version": "sno.report_package.v0",
        "report_package_id": package_id,
        "report_kind": "synthetic_topology",
        "title": "Synthetic Threshold-Graph Topology Sanity Report",
        "evidence_class": "SYNTHETIC_TOPOLOGY_SANITY",
        "claim_classification": "synthetic_topology_sanity_only",
        "source_summary": summary,
        "reproducibility": {
            "command": "uv run ng-synthetic-topology-report-package",
            "seed": summary["seed"],
        },
        "failure_taxonomy": {
            "positive_fixture_failed": "circle, line, or tree did not match the expected synthetic topology signature",
            "negative_control_passed": "destructive_projection matched the expected topology signature when it should fail",
            "adapter_misclassified": "threshold-graph adapter produced an unexpected topology class for a known synthetic fixture",
            "report_generation_failed": "report package could not be rendered from the machine-readable topology summary",
        },
        "limitations": [
            "synthetic topology report package only; not model evidence",
            "threshold-graph signatures are deterministic adapters, not persistent homology or validated topology recovery",
            "intended to verify topology report wiring before model activation experiments",
            "does not validate H1/H2, behavior alignment, or steering",
            *summary.get("limitations", []),
        ],
    }


def render_synthetic_topology_report_markdown(package: dict[str, Any]) -> str:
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
        "| Fixture | Expected Gate | Actual Gate | Case Passed | Expected Topology | Observed Topology |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for case in summary["cases"]:
        lines.append(
            "| "
            f"{case['fixture_kind']} | "
            f"{str(case['expected_gate_passed']).lower()} | "
            f"{str(case['actual_gate_passed']).lower()} | "
            f"{str(case['case_passed']).lower()} | "
            f"{case['expected_topology_class']} | "
            f"{case['observed_topology_class']} |"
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


def write_topology_report_package(package: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    markdown_path = output_dir / "report.md"
    json_path.write_text(json.dumps(package, indent=2, sort_keys=True) + "\n")
    markdown_path.write_text(render_synthetic_topology_report_markdown(package))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def load_topology_report_package(report_dir: Path) -> tuple[dict[str, Any], str]:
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


def validate_topology_report_package(report_dir: Path) -> dict[str, Any]:
    package, markdown = load_topology_report_package(report_dir)
    if package.get("schema_version") != "sno.report_package.v0":
        raise ValueError("report package schema_version must be sno.report_package.v0")
    if package.get("report_kind") != "synthetic_topology":
        raise ValueError("report package report_kind must be synthetic_topology")
    if package.get("evidence_class") != "SYNTHETIC_TOPOLOGY_SANITY":
        raise ValueError("report package evidence_class must be SYNTHETIC_TOPOLOGY_SANITY")
    if package.get("claim_classification") != "synthetic_topology_sanity_only":
        raise ValueError("report package claim_classification must be synthetic_topology_sanity_only")
    summary = package.get("source_summary")
    if not isinstance(summary, dict):
        raise ValueError("report package source_summary must be an object")
    if summary.get("schema_version") != "sno.synthetic_topology_summary.v0":
        raise ValueError("source_summary schema_version must be sno.synthetic_topology_summary.v0")
    if summary.get("passed") is not True:
        raise ValueError("source_summary must have passed=true")
    cases = summary.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("source_summary.cases must be a non-empty list")
    expected_kinds = {fixture_kind for fixture_kind, _, _ in DEFAULT_TOPOLOGY_SUITE}
    actual_kinds = {case.get("fixture_kind") for case in cases if isinstance(case, dict)}
    if actual_kinds != expected_kinds or len(cases) != len(expected_kinds):
        raise ValueError("source_summary.cases must include each topology fixture exactly once")
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("source_summary.cases must contain objects")
        fixture_kind = case.get("fixture_kind")
        expected_gate = fixture_kind != "destructive_projection"
        if case.get("expected_gate_passed") is not expected_gate:
            raise ValueError(f"{fixture_kind} case has wrong expected gate")
        if case.get("actual_gate_passed") is not expected_gate:
            raise ValueError(f"{fixture_kind} case has wrong actual gate")
        if case.get("case_passed") is not True:
            raise ValueError(f"{fixture_kind} case did not pass expectation")
    if summary.get("case_count") != len(cases):
        raise ValueError("source_summary.case_count must match cases length")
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
    if "| Fixture | Expected Gate | Actual Gate | Case Passed | Expected Topology | Observed Topology |" not in markdown:
        raise ValueError("report.md must include a topology case table")
    for limitation in package.get("limitations", []):
        if not isinstance(limitation, str) or not limitation:
            raise ValueError("report package limitations must be non-empty strings")
        if limitation not in markdown:
            raise ValueError(f"report.md is missing limitation: {limitation}")
    return {
        "schema_version": "sno.topology_report_package_validation.v0",
        "report_dir": str(report_dir),
        "report_package_id": package.get("report_package_id"),
        "case_count": len(cases),
        "valid": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate synthetic SNO topology sanity reports.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Synthetic fixture report JSON path.")
    source.add_argument("--fixture", choices=["circle", "line", "tree", "destructive_projection"])
    parser.add_argument("--count", type=int, default=8, help="Point count when using --fixture.")
    parser.add_argument("--seed", type=int, default=0, help="Seed when using --fixture.")
    parser.add_argument("--threshold-multiplier", type=float, default=1.1)
    parser.add_argument("--output", help="Optional output JSON path. Writes to stdout when omitted.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    fixture_report = load_fixture_report(Path(args.input)) if args.input else build_fixture(args.fixture, count=args.count, seed=args.seed)
    report = build_topology_report(fixture_report, threshold_multiplier=args.threshold_multiplier)
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(payload + "\n")
    else:
        print(payload)


def summary_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize deterministic synthetic SNO topology sanity gates.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="Optional output JSON path. Writes to stdout when omitted.")
    args = parser.parse_args(argv)
    report = build_synthetic_topology_summary(seed=args.seed)
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(payload + "\n")
    else:
        print(payload)


def report_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render the synthetic SNO topology report package.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True, help="Directory for report.json and report.md.")
    args = parser.parse_args(argv)
    summary = build_synthetic_topology_summary(seed=args.seed)
    package = build_synthetic_topology_report_package(summary)
    paths = write_topology_report_package(package, Path(args.output_dir))
    print(json.dumps({"schema_version": "sno.topology_report_package_write.v0", "paths": paths}, indent=2, sort_keys=True))


def validate_report_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a synthetic SNO topology report package directory.")
    parser.add_argument("--report-dir", required=True, help="Directory containing report.json and report.md.")
    report = validate_topology_report_package(Path(parser.parse_args(argv).report_dir))
    emit_validation_result(report)


if __name__ == "__main__":
    main()
