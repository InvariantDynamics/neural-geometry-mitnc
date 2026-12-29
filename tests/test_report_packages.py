from __future__ import annotations

import json
from copy import deepcopy

from neural_geometry.metric_reports import (
    build_synthetic_experiment_summary,
    build_synthetic_report_package,
    build_synthetic_sensitivity_report_package,
    build_synthetic_sensitivity_summary,
    report_package_main,
    render_synthetic_sensitivity_report_markdown,
    render_synthetic_report_markdown,
    sensitivity_report_package_main,
    validate_sensitivity_report_package,
    validate_sensitivity_report_package_main,
    validate_report_package,
    validate_report_package_main,
    write_sensitivity_report_package,
    write_report_package,
)


def test_synthetic_report_package_preserves_summary_and_claim_class() -> None:
    summary = build_synthetic_experiment_summary(seed=0)
    package = build_synthetic_report_package(summary)

    assert package["schema_version"] == "sno.report_package.v0"
    assert package["evidence_class"] == "SYNTHETIC_METRIC_SANITY"
    assert package["claim_classification"] == "synthetic_metric_sanity_only"
    assert package["source_summary"] == summary
    assert package["source_summary"]["passed"] is True


def test_synthetic_report_markdown_renders_cases_and_limitations() -> None:
    package = build_synthetic_report_package(build_synthetic_experiment_summary(seed=0))
    markdown = render_synthetic_report_markdown(package)

    assert "# Synthetic Projection Shadow Sanity Report" in markdown
    assert "| destructive_projection | false | false | true |" in markdown
    assert "synthetic report package only; not model evidence" in markdown
    assert "does not validate H1/H2" in markdown


def test_write_report_package_outputs_json_and_markdown(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_report_package(build_synthetic_experiment_summary(seed=0))
    paths = write_report_package(package, tmp_path)

    report_json = json.loads((tmp_path / "report.json").read_text())
    report_md = (tmp_path / "report.md").read_text()
    assert paths == {"json": str(tmp_path / "report.json"), "markdown": str(tmp_path / "report.md")}
    assert report_json["report_package_id"] == package["report_package_id"]
    assert "## Failure Taxonomy" in report_md


def test_report_package_cli_writes_package(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output_dir = tmp_path / "package"
    report_package_main(["--output-dir", str(output_dir)])

    assert (output_dir / "report.json").exists()
    assert (output_dir / "report.md").exists()


def test_validate_report_package_accepts_rendered_package(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_report_package(build_synthetic_experiment_summary(seed=0))
    write_report_package(package, tmp_path)

    report = validate_report_package(tmp_path)
    assert report["schema_version"] == "sno.report_package_validation.v0"
    assert report["report_package_id"] == package["report_package_id"]
    assert report["valid"] is True


def test_validate_report_package_rejects_missing_markdown(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_report_package(build_synthetic_experiment_summary(seed=0))
    write_report_package(package, tmp_path)
    (tmp_path / "report.md").unlink()

    try:
        validate_report_package(tmp_path)
    except ValueError as error:
        assert "missing report.md" in str(error)
    else:
        raise AssertionError("expected missing report.md to fail validation")


def test_validate_report_package_rejects_wrong_claim_class(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_report_package(build_synthetic_experiment_summary(seed=0))
    package["claim_classification"] = "benchmark_evidence"
    write_report_package(package, tmp_path)

    try:
        validate_report_package(tmp_path)
    except ValueError as error:
        assert "claim_classification" in str(error)
    else:
        raise AssertionError("expected wrong claim classification to fail validation")


def test_validate_report_package_rejects_missing_markdown_limitation(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_report_package(build_synthetic_experiment_summary(seed=0))
    write_report_package(package, tmp_path)
    markdown = (tmp_path / "report.md").read_text().replace("- synthetic report package only; not model evidence\n", "")
    (tmp_path / "report.md").write_text(markdown)

    try:
        validate_report_package(tmp_path)
    except ValueError as error:
        assert "missing limitation" in str(error)
    else:
        raise AssertionError("expected missing markdown limitation to fail validation")


def test_validate_report_package_rejects_destructive_control_passing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_report_package(build_synthetic_experiment_summary(seed=0))
    corrupted = deepcopy(package)
    corrupted["source_summary"]["cases"][-1]["actual_gate_passed"] = True
    write_report_package(corrupted, tmp_path)

    try:
        validate_report_package(tmp_path)
    except ValueError as error:
        assert "destructive_projection" in str(error)
    else:
        raise AssertionError("expected destructive control passing to fail validation")


def test_validate_report_package_cli_emits_validation_report(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_report_package(build_synthetic_experiment_summary(seed=0))
    write_report_package(package, tmp_path)

    validate_report_package_main(["--report-dir", str(tmp_path)])
    assert '"schema_version": "sno.report_package_validation.v0"' in capsys.readouterr().out


def test_synthetic_sensitivity_report_package_preserves_condition_summary() -> None:
    summary = build_synthetic_sensitivity_summary(seeds=(0, 1))
    package = build_synthetic_sensitivity_report_package(summary)

    assert package["schema_version"] == "sno.report_package.v0"
    assert package["report_kind"] == "synthetic_sensitivity"
    assert package["evidence_class"] == "SYNTHETIC_METRIC_SANITY"
    assert package["claim_classification"] == "synthetic_metric_sanity_only"
    assert package["source_summary"] == summary
    assert package["source_summary"]["schema_version"] == "sno.synthetic_sensitivity_summary.v0"


def test_synthetic_sensitivity_report_markdown_renders_conditions_and_limitations() -> None:
    package = build_synthetic_sensitivity_report_package(build_synthetic_sensitivity_summary(seeds=(0,)))
    markdown = render_synthetic_sensitivity_report_markdown(package)

    assert "# Synthetic Projection Shadow Sensitivity Report" in markdown
    assert "## Conditions" in markdown
    assert "| destructive_projection | 8 | 0 | false | false | true |" in markdown
    assert "condition rows are required" in markdown
    assert "does not validate H1/H2" in markdown


def test_write_sensitivity_report_package_outputs_json_and_markdown(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_sensitivity_report_package(build_synthetic_sensitivity_summary(seeds=(0,)))
    paths = write_sensitivity_report_package(package, tmp_path)

    report_json = json.loads((tmp_path / "report.json").read_text())
    report_md = (tmp_path / "report.md").read_text()
    assert paths == {"json": str(tmp_path / "report.json"), "markdown": str(tmp_path / "report.md")}
    assert report_json["report_package_id"] == package["report_package_id"]
    assert "## Conditions" in report_md


def test_sensitivity_report_package_cli_writes_package(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output_dir = tmp_path / "package"
    sensitivity_report_package_main(["--seeds", "0", "--output-dir", str(output_dir)])

    assert (output_dir / "report.json").exists()
    assert (output_dir / "report.md").exists()


def test_validate_sensitivity_report_package_accepts_rendered_package(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_sensitivity_report_package(build_synthetic_sensitivity_summary(seeds=(0,)))
    write_sensitivity_report_package(package, tmp_path)

    report = validate_sensitivity_report_package(tmp_path)
    assert report["schema_version"] == "sno.sensitivity_report_package_validation.v0"
    assert report["report_package_id"] == package["report_package_id"]
    assert report["condition_count"] == 11
    assert report["valid"] is True


def test_validate_sensitivity_report_package_rejects_wrong_summary_schema(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_sensitivity_report_package(build_synthetic_sensitivity_summary(seeds=(0,)))
    package["source_summary"]["schema_version"] = "sno.synthetic_experiment_summary.v0"
    write_sensitivity_report_package(package, tmp_path)

    try:
        validate_sensitivity_report_package(tmp_path)
    except ValueError as error:
        assert "source_summary schema_version" in str(error)
    else:
        raise AssertionError("expected wrong sensitivity summary schema to fail validation")


def test_validate_sensitivity_report_package_rejects_missing_condition(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_sensitivity_report_package(build_synthetic_sensitivity_summary(seeds=(0,)))
    corrupted = deepcopy(package)
    corrupted["source_summary"]["conditions"] = corrupted["source_summary"]["conditions"][1:]
    corrupted["source_summary"]["condition_count"] = len(corrupted["source_summary"]["conditions"])
    write_sensitivity_report_package(corrupted, tmp_path)

    try:
        validate_sensitivity_report_package(tmp_path)
    except ValueError as error:
        assert "every declared count/seed/fixture condition" in str(error)
    else:
        raise AssertionError("expected missing sensitivity condition to fail validation")


def test_validate_sensitivity_report_package_rejects_destructive_control_passing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_sensitivity_report_package(build_synthetic_sensitivity_summary(seeds=(0,)))
    corrupted = deepcopy(package)
    destructive = next(
        condition
        for condition in corrupted["source_summary"]["conditions"]
        if condition["fixture_kind"] == "destructive_projection"
    )
    destructive["actual_gate_passed"] = True
    write_sensitivity_report_package(corrupted, tmp_path)

    try:
        validate_sensitivity_report_package(tmp_path)
    except ValueError as error:
        assert "wrong actual gate" in str(error)
    else:
        raise AssertionError("expected destructive sensitivity control passing to fail validation")


def test_validate_sensitivity_report_package_rejects_aggregate_only_markdown(tmp_path) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_sensitivity_report_package(build_synthetic_sensitivity_summary(seeds=(0,)))
    write_sensitivity_report_package(package, tmp_path)
    markdown = (tmp_path / "report.md").read_text().replace("## Conditions", "## Aggregate")
    (tmp_path / "report.md").write_text(markdown)

    try:
        validate_sensitivity_report_package(tmp_path)
    except ValueError as error:
        assert "## Conditions" in str(error)
    else:
        raise AssertionError("expected aggregate-only sensitivity markdown to fail validation")


def test_validate_sensitivity_report_package_cli_emits_validation_report(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    package = build_synthetic_sensitivity_report_package(build_synthetic_sensitivity_summary(seeds=(0,)))
    write_sensitivity_report_package(package, tmp_path)

    validate_sensitivity_report_package_main(["--report-dir", str(tmp_path)])
    assert '"schema_version": "sno.sensitivity_report_package_validation.v0"' in capsys.readouterr().out
