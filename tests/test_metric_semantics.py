from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.metric_semantics import (
    build_metric_semantics_crosswalk,
    main,
    validate_main,
    validate_metric_semantics_crosswalk,
)


def test_metric_semantics_crosswalk_freezes_v0_without_claim_upgrade() -> None:
    crosswalk = build_metric_semantics_crosswalk()
    validation = validate_metric_semantics_crosswalk(crosswalk)

    assert validation["valid"] is True
    assert crosswalk["crosswalk_status"] == "formal_v1_implemented_legacy_v0_frozen"
    assert crosswalk["compatibility_policy"]["rewrite_v0_values"] is False
    assert crosswalk["compatibility_policy"]["upgrade_v0_claims"] is False
    assert crosswalk["metrics"]["PS"]["alignment"] == "transform_mismatch"
    assert crosswalk["metrics"]["SO"]["alignment"] == "aggregation_and_component_mismatch"
    assert crosswalk["metrics"]["LGDisc"]["alignment"] == "different_measured_object"
    assert crosswalk["metrics"]["LGDisc"]["legacy_proxy_semantic_id"] == "LGD_bounded_proxy"
    assert crosswalk["metrics"]["LGDisc"]["replacement_metric_id"] == "LGDisc_v1"
    assert all(metric["formal_metric_implemented"] is True for metric in crosswalk["metrics"].values())
    assert all(metric["claim_ready"] is False for metric in crosswalk["metrics"].values())


def test_metric_semantics_crosswalk_rejects_claim_upgrade() -> None:
    crosswalk = build_metric_semantics_crosswalk()
    crosswalk["metrics"]["LGDisc"]["claim_ready"] = True

    validation = validate_metric_semantics_crosswalk(crosswalk)

    assert validation["valid"] is False
    assert "LGDisc_must_remain_claim_blocked" in validation["errors"]


def test_metric_semantics_crosswalk_rejects_semantic_promotion_and_replacement_drift() -> None:
    crosswalk = build_metric_semantics_crosswalk()
    crosswalk["metrics"]["PSE"]["alignment"] = "exact_match"
    crosswalk["metrics"]["PSE"]["replacement_metric_id"] = "PSE_v0_promoted"

    validation = validate_metric_semantics_crosswalk(crosswalk)

    assert validation["valid"] is False
    assert "crosswalk_does_not_match_frozen_v1_contract" in validation["errors"]


def test_metric_semantics_cli_writes_and_validates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "metric_semantics_crosswalk.json"

    main(["--repo-root", str(Path.cwd()), "--output", str(output)])
    validate_main(["--crosswalk", str(output)])

    assert output.exists()
    assert json.loads(output.read_text())["schema_version"] == "sno.metric_semantics_crosswalk.v1"
    assert capsys.readouterr().out.count('"valid": true') == 2
