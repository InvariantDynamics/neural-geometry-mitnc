from __future__ import annotations

import json

import pytest

from neural_geometry.synthetic_fixtures import build_fixture
from neural_geometry.topology_reports import (
    build_synthetic_topology_report_package,
    build_synthetic_topology_summary,
    build_topology_report,
    graph_signature,
    inferred_edge_threshold,
    main,
    render_synthetic_topology_report_markdown,
    report_package_main,
    summary_main,
    threshold_edges,
    validate_report_package_main,
    validate_topology_report_package,
    write_topology_report_package,
)


def test_threshold_graph_signature_classifies_cycle() -> None:
    fixture = build_fixture("circle", count=8, seed=0)
    report = build_topology_report(fixture)

    assert report["schema_version"] == "sno.synthetic_topology_report.v0"
    assert report["evidence_class"] == "SYNTHETIC_TOPOLOGY_SANITY"
    assert report["gate"]["passed"] is True
    assert report["expected_topology"]["signature"]["topology_class"] == "cycle_graph"
    assert report["observed_topology"]["signature"]["topology_class"] == "cycle_graph"
    assert report["observed_topology"]["signature"]["cycle_rank"] == 1


def test_threshold_graph_signature_classifies_line_path() -> None:
    report = build_topology_report(build_fixture("line", count=8, seed=0))

    observed = report["observed_topology"]["signature"]
    assert report["gate"]["passed"] is True
    assert observed["topology_class"] == "path_graph"
    assert observed["leaf_count"] == 2
    assert observed["branch_node_count"] == 0


def test_threshold_graph_signature_classifies_tree() -> None:
    report = build_topology_report(build_fixture("tree", count=7, seed=0))

    observed = report["observed_topology"]["signature"]
    assert report["gate"]["passed"] is True
    assert observed["topology_class"] == "tree_graph"
    assert observed["leaf_count"] == 4
    assert observed["branch_node_count"] == 2


def test_destructive_projection_fails_cycle_topology_signature() -> None:
    report = build_topology_report(build_fixture("destructive_projection", count=8, seed=0))

    assert report["gate"]["passed"] is False
    assert report["expected_topology"]["signature"]["topology_class"] == "cycle_graph"
    assert report["observed_topology"]["signature"]["topology_class"] != "cycle_graph"


def test_topology_summary_enforces_positive_and_control_split() -> None:
    summary = build_synthetic_topology_summary(seed=0)

    assert summary["schema_version"] == "sno.synthetic_topology_summary.v0"
    assert summary["passed"] is True
    assert summary["case_count"] == 4
    assert [(case["fixture_kind"], case["actual_gate_passed"]) for case in summary["cases"]] == [
        ("circle", True),
        ("line", True),
        ("tree", True),
        ("destructive_projection", False),
    ]


def test_topology_report_cli_writes_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "topology.json"
    main(["--fixture", "circle", "--count", "8", "--output", str(output)])

    payload = json.loads(output.read_text())
    assert payload["input_fixture_id"] == "synthetic_circle_n8_seed0"
    assert payload["gate"]["passed"] is True


def test_topology_summary_cli_writes_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "summary.json"
    summary_main(["--output", str(output)])

    payload = json.loads(output.read_text())
    assert payload["passed"] is True
    assert payload["gate"]["name"] == "SYNTHETIC_TOPOLOGY_SUMMARY_GATE"


def test_topology_adapter_rejects_invalid_distance_matrix() -> None:
    with pytest.raises(ValueError, match="square distance matrix"):
        threshold_edges([[0.0, 1.0], [1.0]], 1.0)

    with pytest.raises(ValueError, match="positive distance"):
        inferred_edge_threshold([[0.0, 0.0], [0.0, 0.0]])


def test_graph_signature_records_disconnected_graph() -> None:
    signature = graph_signature(4, [(0, 1), (2, 3)])

    assert signature["component_count"] == 2
    assert signature["component_sizes"] == [2, 2]
    assert signature["topology_class"] == "disconnected_graph"


def test_topology_report_package_preserves_summary_and_claim_class() -> None:
    summary = build_synthetic_topology_summary(seed=0)
    package = build_synthetic_topology_report_package(summary)

    assert package["schema_version"] == "sno.report_package.v0"
    assert package["report_kind"] == "synthetic_topology"
    assert package["evidence_class"] == "SYNTHETIC_TOPOLOGY_SANITY"
    assert package["claim_classification"] == "synthetic_topology_sanity_only"
    assert package["source_summary"] == summary
    assert package["source_summary"]["passed"] is True


def test_topology_report_markdown_renders_cases_and_limitations() -> None:
    package = build_synthetic_topology_report_package(build_synthetic_topology_summary(seed=0))
    markdown = render_synthetic_topology_report_markdown(package)

    assert "# Synthetic Threshold-Graph Topology Sanity Report" in markdown
    assert "| destructive_projection | false | false | true |" in markdown
    assert "synthetic topology report package only; not model evidence" in markdown
    assert "not persistent homology" in markdown


def test_write_topology_report_package_outputs_json_and_markdown(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_topology_report_package(build_synthetic_topology_summary(seed=0))
    paths = write_topology_report_package(package, tmp_path)

    report_json = json.loads((tmp_path / "report.json").read_text())
    report_md = (tmp_path / "report.md").read_text()
    assert paths == {"json": str(tmp_path / "report.json"), "markdown": str(tmp_path / "report.md")}
    assert report_json["report_package_id"] == package["report_package_id"]
    assert "## Failure Taxonomy" in report_md


def test_topology_report_package_cli_writes_package(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output_dir = tmp_path / "package"
    report_package_main(["--output-dir", str(output_dir)])

    assert (output_dir / "report.json").exists()
    assert (output_dir / "report.md").exists()


def test_validate_topology_report_package_accepts_rendered_package(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_topology_report_package(build_synthetic_topology_summary(seed=0))
    write_topology_report_package(package, tmp_path)

    report = validate_topology_report_package(tmp_path)
    assert report["schema_version"] == "sno.topology_report_package_validation.v0"
    assert report["report_package_id"] == package["report_package_id"]
    assert report["case_count"] == 4
    assert report["valid"] is True


def test_validate_topology_report_package_rejects_wrong_claim_class(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_topology_report_package(build_synthetic_topology_summary(seed=0))
    package["claim_classification"] = "benchmark_evidence"
    write_topology_report_package(package, tmp_path)

    with pytest.raises(ValueError, match="claim_classification"):
        validate_topology_report_package(tmp_path)


def test_validate_topology_report_package_rejects_destructive_control_passing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_topology_report_package(build_synthetic_topology_summary(seed=0))
    destructive = next(case for case in package["source_summary"]["cases"] if case["fixture_kind"] == "destructive_projection")
    destructive["actual_gate_passed"] = True
    write_topology_report_package(package, tmp_path)

    with pytest.raises(ValueError, match="destructive_projection"):
        validate_topology_report_package(tmp_path)


def test_validate_topology_report_package_rejects_missing_markdown_limitation(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_topology_report_package(build_synthetic_topology_summary(seed=0))
    write_topology_report_package(package, tmp_path)
    markdown = (tmp_path / "report.md").read_text().replace("- synthetic topology report package only; not model evidence\n", "")
    (tmp_path / "report.md").write_text(markdown)

    with pytest.raises(ValueError, match="missing limitation"):
        validate_topology_report_package(tmp_path)


def test_validate_topology_report_package_cli_emits_validation_report(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_topology_report_package(build_synthetic_topology_summary(seed=0))
    write_topology_report_package(package, tmp_path)

    validate_report_package_main(["--report-dir", str(tmp_path)])
    assert '"schema_version": "sno.topology_report_package_validation.v0"' in capsys.readouterr().out
