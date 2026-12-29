from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

from neural_geometry.artifact_io import load_json_object
from neural_geometry.project_governance import (
    validate_maturity_ledger,
    validate_project_governance,
    validate_surface_registry,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
MATURITY_PATH = REPO_ROOT / "protocols/governance/project_maturity_ledger_v1.json"
SURFACE_PATH = REPO_ROOT / "protocols/governance/executable_surface_registry_v1.json"


def test_committed_project_governance_contracts_validate() -> None:
    report = validate_project_governance(
        maturity_ledger=load_json_object(MATURITY_PATH),
        surface_registry=load_json_object(SURFACE_PATH),
        repo_root=REPO_ROOT,
    )

    assert report["valid"] is True
    assert report["maturity"]["entry_count"] >= 10
    assert report["surfaces"]["package_entry_point_count"] >= 200
    assert report["surfaces"]["package_entry_point_import_error_count"] == 0
    assert report["surfaces"]["package_entry_point_undocumented_command_count"] == 0
    assert report["surfaces"]["unregistered_file_surfaces"] == []


def test_maturity_ledger_rejects_claim_upgrade_and_missing_reference() -> None:
    ledger = copy.deepcopy(load_json_object(MATURITY_PATH))
    ledger["entries"][0]["scientific_claim_ready"] = True
    ledger["entries"][0]["artifact_refs"] = ["does/not/exist.md"]

    report = validate_maturity_ledger(ledger, repo_root=REPO_ROOT)

    assert report["valid"] is False
    assert "supported_python_research_harness_scientific_claim_ready_must_be_false" in report["errors"]
    assert "supported_python_research_harness_reference_not_found" in report["errors"]


def test_surface_registry_rejects_entrypoint_drift_and_unclassified_surface() -> None:
    registry = copy.deepcopy(load_json_object(SURFACE_PATH))
    registry["package_entry_points"]["mapping_sha256"] = "0" * 64
    registry["file_surfaces"] = registry["file_surfaces"][:-1]

    report = validate_surface_registry(registry, repo_root=REPO_ROOT)

    assert report["valid"] is False
    assert "package_entry_point_mapping_sha256_mismatch" in report["errors"]
    assert "file_surface_inventory_mismatch" in report["errors"]
    assert report["unregistered_file_surfaces"] == [
        "src/neural_geometry/tomographic_feature_ablation_observer.py"
    ]


def test_surface_registry_reports_canonical_command_documentation_gaps() -> None:
    registry = copy.deepcopy(load_json_object(SURFACE_PATH))
    registry["package_entry_points"]["canonical_command_contract"] = "README.md"

    report = validate_surface_registry(registry, repo_root=REPO_ROOT)

    assert report["valid"] is False
    assert "package_entry_point_command_contract_gap" in report["errors"]
    assert "package_entry_point_documented_count_mismatch" in report["errors"]
    assert report["package_entry_point_undocumented_command_count"] > 0


def test_governance_validator_process_exits_nonzero_with_structured_json(tmp_path: Path) -> None:
    invalid_maturity = tmp_path / "invalid_maturity.json"
    invalid_maturity.write_text(json.dumps({"schema_version": "wrong"}))
    code = (
        "from neural_geometry.project_governance import main; "
        f"main(['--repo-root', {str(REPO_ROOT)!r}, '--maturity-ledger', {str(invalid_maturity)!r}, "
        f"'--surface-registry', {str(SURFACE_PATH)!r}])"
    )

    completed = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)

    assert completed.returncode == 1
    assert completed.stderr == ""
    assert json.loads(completed.stdout)["valid"] is False
