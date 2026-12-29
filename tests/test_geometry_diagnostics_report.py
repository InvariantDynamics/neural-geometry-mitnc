from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from neural_geometry.geometry_diagnostics_report import (
    GATE_IDS,
    REPORT_SCHEMA_VERSION,
    build_geometry_diagnostics_report,
    main,
    validate_geometry_diagnostics_report,
    validate_main,
)


def test_geometry_diagnostics_report_passes_all_gates() -> None:
    report = build_geometry_diagnostics_report()
    assert report["schema_version"] == REPORT_SCHEMA_VERSION
    assert set(report["gates"]) == set(GATE_IDS)
    assert all(report["gates"].values())
    assert report["passed"] is True

    sentinels = {case["fixture_kind"]: case for case in report["sentinels"]}
    assert sentinels["circle"]["actual_beta_1"] == 1
    assert sentinels["line"]["actual_beta_1"] == 0
    assert sentinels["tree"]["actual_beta_1"] == 0
    assert sentinels["destructive_projection"]["actual_beta_1"] == 0

    for comparison in report["stability"]["comparisons"]:
        assert comparison["passed"] is True
        assert comparison["bottleneck_distance"] <= comparison["chord_bound"]

    matched = report["alignment"]["matched"]["rho_geo"]
    control = report["alignment"]["shuffled_control"]["rho_geo"]
    assert matched >= 0.5
    assert matched > control


def test_geometry_diagnostics_report_is_deterministic() -> None:
    first = build_geometry_diagnostics_report()
    second = build_geometry_diagnostics_report()
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_validate_geometry_diagnostics_report_accepts() -> None:
    validation = validate_geometry_diagnostics_report(build_geometry_diagnostics_report())
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["gate_count"] == len(GATE_IDS)


def test_validate_geometry_diagnostics_report_rejections() -> None:
    base = build_geometry_diagnostics_report()

    schema_drift = copy.deepcopy(base)
    schema_drift["schema_version"] = "sno.geometry_diagnostics_report.v1"
    validation = validate_geometry_diagnostics_report(schema_drift)
    assert "unsupported_schema" in validation["errors"]

    gate_flip = copy.deepcopy(base)
    gate_flip["gates"]["sentinel_circle_beta1"] = False
    validation = validate_geometry_diagnostics_report(gate_flip)
    assert "gate_not_passed" in validation["errors"]

    stability_drift = copy.deepcopy(base)
    stability_drift["stability"]["comparisons"][0]["passed"] = False
    validation = validate_geometry_diagnostics_report(stability_drift)
    assert "stability_bound_exceeded" in validation["errors"]

    control_drift = copy.deepcopy(base)
    control_drift["alignment"]["shuffled_control"]["rho_geo"] = control_drift[
        "alignment"
    ]["matched"]["rho_geo"] + 0.1
    validation = validate_geometry_diagnostics_report(control_drift)
    assert "alignment_control_ordering_drifted" in validation["errors"]

    marker = copy.deepcopy(base)
    marker["limitations"] = ["includes prompt_text rows"]
    validation = validate_geometry_diagnostics_report(marker)
    assert "prohibited_marker:prompt_text" in validation["errors"]


def test_geometry_diagnostics_cli(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "report.json"
    rc = main(["--output", str(output)])
    assert rc == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["validation"]["valid"] is True
    capsys.readouterr()

    rc = validate_main(["--report", str(output)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True

    tampered = json.loads(output.read_text(encoding="utf-8"))
    tampered["report"]["gates"]["alignment_matched_beats_shuffled"] = False
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    rc = validate_main(["--report", str(tampered_path)])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert "gate_not_passed" in out["errors"]
