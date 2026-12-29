"""Cross-repository parity between neural-geometry and neural-stratum M2-R4 diagnostics."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.geometry_diagnostics_report import (
    build_geometry_diagnostics_report,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SIBLING_MODULE = (
    REPO_ROOT.parent
    / "neural-stratum"
    / "src"
    / "neural_stratum_dev"
    / "geometry_diagnostics.py"
)
EXPECTED_REPORT_SHA256 = (
    "d7e3fff68d5c321f70177ecfc9b1d5c01ab709c83a5bf8405ba80e355c262808"
)


@lru_cache(maxsize=1)
def _load_sibling() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_neural_stratum_geometry_diagnostics", SIBLING_MODULE
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _compact_sha256(payload: Any) -> str:
    raw = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_neural_stratum_geometry_diagnostics_matches_neural_geometry() -> None:
    if not SIBLING_MODULE.is_file():
        pytest.skip(f"sibling module not present: {SIBLING_MODULE}")
    sibling = _load_sibling()
    local_report = build_geometry_diagnostics_report()
    sibling_report = sibling.build_geometry_diagnostics_report()
    assert sibling_report == local_report
    assert _compact_sha256(sibling_report) == EXPECTED_REPORT_SHA256
    assert _compact_sha256(local_report) == EXPECTED_REPORT_SHA256

    summary = sibling.summarize_geometry_diagnostics(
        sibling_report,
        source_revision="527988bbcecae67f0cc7b91b7432671527083cef",
        report_sha256=EXPECTED_REPORT_SHA256,
    )
    assert summary["schemaVersion"] == "sno.geometry_diagnostics_report.v0"
    assert summary["betti0"] == 1
    assert summary["betti1"] == 1
    assert summary["outputDistanceMetric"] == "hellinger"
    assert summary["rhoGeoMatched"] == 0.9855147447400142
    assert summary["rhoGeoShuffledControl"] == -0.15602857057610592
    assert summary["gateVerdict"] == "diagnostic_pass"
    assert summary["bottleneckStabilityMargin"] > 0.0
