from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from neural_geometry.cli_validation import emit_validation_result, validation_succeeded
from neural_geometry.metric_semantics import build_metric_semantics_crosswalk


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ({"valid": True}, True),
        ({"passed": False}, False),
        ({"overall_passed": True}, True),
    ],
)
def test_validation_succeeded_accepts_supported_boolean_keys(report: dict[str, bool], expected: bool) -> None:
    assert validation_succeeded(report) is expected


def test_validation_succeeded_rejects_missing_boolean_status() -> None:
    with pytest.raises(ValueError, match="boolean validity key"):
        validation_succeeded({"valid": "true"})


def test_emit_validation_result_prints_valid_report(capsys: pytest.CaptureFixture[str]) -> None:
    report = {"schema_version": "test.validation.v0", "valid": True}

    assert emit_validation_result(report) is report
    assert json.loads(capsys.readouterr().out) == report


def test_emit_validation_result_exits_nonzero_for_invalid_report(capsys: pytest.CaptureFixture[str]) -> None:
    report = {"schema_version": "test.validation.v0", "valid": False, "errors": ["invalid"]}

    with pytest.raises(SystemExit) as exc_info:
        emit_validation_result(report)

    assert exc_info.value.code == 1
    assert json.loads(capsys.readouterr().out) == report


def test_migrated_validator_process_exits_nonzero_and_emits_json(tmp_path: Path) -> None:
    invalid_dataset = tmp_path / "invalid_feature_dataset.json"
    invalid_dataset.write_text(json.dumps({"schema_version": "wrong"}))
    code = (
        "from neural_geometry.tomographic_feature_dataset import validate_main; "
        f"validate_main(['--dataset', {str(invalid_dataset)!r}])"
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    assert completed.stderr == ""
    assert json.loads(completed.stdout)["valid"] is False


def test_validator_process_exits_zero_and_emits_json_for_valid_contract(tmp_path: Path) -> None:
    crosswalk = tmp_path / "metric_crosswalk.json"
    crosswalk.write_text(json.dumps(build_metric_semantics_crosswalk()))
    code = (
        "from neural_geometry.metric_semantics import validate_main; "
        f"validate_main(['--crosswalk', {str(crosswalk)!r}])"
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    assert json.loads(completed.stdout)["valid"] is True
