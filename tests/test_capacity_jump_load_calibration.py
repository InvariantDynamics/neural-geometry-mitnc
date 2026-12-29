from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.capacity_jump_load_calibration import (
    validate_main,
    write_load_calibration_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_missing_authorization_stops_before_any_probe_or_output(tmp_path: Path) -> None:
    calls: list[str] = []

    def forbidden() -> dict[str, int]:
        calls.append("probe")
        raise AssertionError("probe must not run")

    with pytest.raises(PermissionError, match="separate explicit authorization"):
        write_load_calibration_package(
            repo_root=REPO_ROOT,
            output_dir=tmp_path / "output",
            hf_hub_cache=tmp_path / "cache",
            authorize_capacity_jump_load_calibration=False,
            memory_probe=forbidden,
            host_probe=forbidden,
        )
    assert calls == []
    assert (tmp_path / "output").exists() is False
    assert (tmp_path / "cache").exists() is False


def test_authorized_load_calibration_remains_blocked_before_any_probe_or_output(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def forbidden_probe() -> dict[str, object]:
        calls.append("probe")
        raise AssertionError("asset gate must stop before any probe")

    def forbidden_child(**_: object) -> tuple[dict[str, object], int]:
        calls.append("child")
        raise AssertionError("asset gate must stop before any child")

    with pytest.raises(PermissionError, match="real-snapshot asset attestation"):
        write_load_calibration_package(
            repo_root=REPO_ROOT,
            output_dir=tmp_path / "output",
            hf_hub_cache=tmp_path / "cache",
            authorize_capacity_jump_load_calibration=True,
            memory_probe=forbidden_probe,
            host_probe=forbidden_probe,
            child_runner=forbidden_child,
        )

    assert calls == []
    assert (tmp_path / "output").exists() is False
    assert (tmp_path / "cache").exists() is False


def test_load_calibrator_validation_cli_is_synthetic_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    validate_main(["--repo-root", str(REPO_ROOT)])
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["synthetic_only"] is True
    assert report["model_cache_read"] is False
    assert report["hardware_memory_read"] is False
    assert report["model_loaded"] is False
    assert report["capacity_one_shot_authorized"] is False
    assert report["real_snapshot_asset_attestation_bound"] is False
    assert report["load_calibration_execution_ready"] is False
    assert report["next_step"] == (
        "separate_authority_bearing_real_snapshot_asset_attestation"
    )
