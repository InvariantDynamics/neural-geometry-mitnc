from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PURE_RETROSPECTIVE_MODULES = (
    "neural_geometry.artifact_lineage",
    "neural_geometry.lineage_disposition",
    "neural_geometry.formal_metrics",
    "neural_geometry.cyclic_benchmark_gates",
    "neural_geometry.cyclic_family_diagnostics",
    "neural_geometry.cyclic_behavior_diagnostics",
    "neural_geometry.lab_index",
)


def test_retrospective_stage1_modules_import_without_site_packages() -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    command = "\n".join(f"__import__({module!r})" for module in PURE_RETROSPECTIVE_MODULES)

    completed = subprocess.run(
        [sys.executable, "-S", "-c", command],
        cwd=REPO_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
