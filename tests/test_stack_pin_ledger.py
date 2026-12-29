from __future__ import annotations

import copy
import subprocess
from pathlib import Path

from neural_geometry.stack_pin_ledger import (
    STACK_PIN_LEDGER_SCHEMA_VERSION,
    STACK_VALIDATION_MATRIX_SCHEMA_VERSION,
    detect_repository_drift,
    load_stack_pin_ledger,
    repository_roots_from_ledger,
    validate_stack_pin_ledger,
    validation_matrix_from_ledger,
    verify_stack_pin_ledger_clean,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = REPO_ROOT / "protocols/governance/stack_pin_ledger_v1.json"
RESONANCE_ROOT = REPO_ROOT.parent


def test_committed_stack_pin_ledger_is_valid_and_indexed() -> None:
    ledger = load_stack_pin_ledger(LEDGER_PATH)
    assert ledger["schema_version"] == STACK_PIN_LEDGER_SCHEMA_VERSION
    validation = validate_stack_pin_ledger(ledger)
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["repository_count"] == 6
    assert set(validation["repo_ids"]) == {
        "neural-geometry",
        "systems-resonance",
        "structural-observability-algorithms",
        "structural-observability",
        "structural-spectrography",
        "neural-observatory",
    }


def test_ledger_adapter_pin_mismatch_is_detected(tmp_path: Path) -> None:
    ledger = load_stack_pin_ledger(LEDGER_PATH)
    observer_repo = RESONANCE_ROOT / "observer-frame-system"
    if not observer_repo.is_dir():
        return
    mismatched = copy.deepcopy(ledger)
    mismatched["ofs_adapter_pins"]["neural_geometry_commit"] = "0" * 40
    validation = validate_stack_pin_ledger(
        mismatched, ofs_adapter_repo=observer_repo
    )
    assert validation["valid"] is False
    assert "ofs_adapter_pin_mismatch:NEURAL_GEOMETRY_COMMIT" in validation["errors"]

    missing = copy.deepcopy(ledger)
    missing["ofs_adapter_pins"]["reliability_instrumentation_commit"] = "0" * 40
    validation = validate_stack_pin_ledger(missing, ofs_adapter_repo=observer_repo)
    assert validation["valid"] is False
    assert "ofs_adapter_pin_mismatch:RELIABILITY_INSTRUMENTATION_COMMIT" in validation["errors"]


def test_repository_roots_resolve_default_relative_paths() -> None:
    ledger = load_stack_pin_ledger(LEDGER_PATH)
    roots = repository_roots_from_ledger(ledger, REPO_ROOT)
    assert len(roots) == 6
    assert roots["neural-geometry"] == REPO_ROOT.resolve()
    assert roots["systems-resonance"] == (REPO_ROOT.parent / "systems-resonance-mitnc").resolve()
    assert roots["structural-observability"] == (REPO_ROOT.parent / "structural-observability-mitnc").resolve()


def test_verify_stack_pin_ledger_clean_checks_commit_and_worktree(tmp_path: Path) -> None:
    base = tmp_path / "base"
    repo = base / "primary"
    sibling = base / "sibling"
    for path in (repo, sibling):
        path.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=path, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)
        (path / "README.md").write_text("hello\n")
        subprocess.run(["git", "add", "README.md"], cwd=path, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)
    repo_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    sibling_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=sibling, capture_output=True, text=True, check=True
    ).stdout.strip()
    ledger = {
        "repositories": [
            {"repo_id": "primary", "default_relative_path": ".", "main_commit": repo_commit},
            {"repo_id": "sibling", "default_relative_path": "../sibling", "main_commit": sibling_commit},
        ]
    }
    report = verify_stack_pin_ledger_clean(ledger, repo, expected_ref="HEAD")
    assert report["valid"] is True
    assert set(report["checked_repositories"]) == {"primary", "sibling"}
    assert all(item["dirty"] is False for item in report["checked_repositories"].values())

    (sibling / "README.md").write_text("dirty\n")
    dirty = verify_stack_pin_ledger_clean(ledger, repo, expected_ref="HEAD")
    assert dirty["valid"] is False
    assert "dirty_worktree:sibling" in dirty["errors"]


def test_ledger_matches_current_ofs_adapter_and_runtime_selection_when_available() -> None:
    ledger = load_stack_pin_ledger(LEDGER_PATH)
    observer_roots = [
        RESONANCE_ROOT / ".worktrees/roadmap-20261224/observer-frame-system",
        RESONANCE_ROOT / "observer-frame-system",
    ]
    ofs_repo = next((path for path in observer_roots if path.is_dir()), None)
    runtime_roots = [
        RESONANCE_ROOT / ".worktrees/roadmap-20261224/ofs-runtime",
        RESONANCE_ROOT / "ofs-runtime",
    ]
    runtime_repo = next((path for path in runtime_roots if path.is_dir()), None)
    validation = validate_stack_pin_ledger(
        ledger,
        ofs_adapter_repo=ofs_repo,
        ofs_runtime_repo=runtime_repo,
    )
    assert validation["valid"] is True, validation["errors"]
    if ofs_repo is not None:
        assert validation["ofs_adapter_check"]["checked"] is True
    if runtime_repo is not None:
        assert validation["ofs_runtime_selection_check"]["checked"] is True


def test_ledger_validation_rejects_malformed_and_duplicate_entries() -> None:
    ledger = load_stack_pin_ledger(LEDGER_PATH)
    invalid = copy.deepcopy(ledger)
    invalid["authority"] = "FULL_AUTHORITY"
    invalid["repositories"][0]["main_commit"] = "not-a-commit"
    invalid["repositories"].append(copy.deepcopy(invalid["repositories"][0]))
    invalid["contract_digests"]["bad"] = "sha256:nothex"
    validation = validate_stack_pin_ledger(invalid)
    assert validation["valid"] is False
    assert "authority_must_be_NO_AUTHORITY" in validation["errors"]
    assert "repositories[0]_invalid_main_commit" in validation["errors"]
    assert any(error.startswith("repositories[") and "duplicate_or_empty_repo_id" in error for error in validation["errors"])
    assert "contract_digests_invalid_bad" in validation["errors"]


def test_validation_matrix_is_deterministic_and_metadata_only() -> None:
    ledger = load_stack_pin_ledger(LEDGER_PATH)
    matrix = validation_matrix_from_ledger(ledger)
    assert matrix["schema_version"] == STACK_VALIDATION_MATRIX_SCHEMA_VERSION
    assert matrix["authority"] == "NO_AUTHORITY"
    assert matrix["execution_performed"] is False
    assert matrix["command_count"] >= len(matrix["matrix"])
    by_id = {item["repo_id"]: item for item in matrix["matrix"]}
    assert "uv run pytest -q" in by_id["neural-geometry"]["validation_commands"]
    assert "make validate" in by_id["structural-spectrography"]["validation_commands"]
    assert matrix == validation_matrix_from_ledger(ledger)


def test_detect_repository_drift_checks_commit_and_cleanliness(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("hello\n")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    ledger = {
        "repositories": [
            {"repo_id": "demo", "main_commit": commit}
        ]
    }
    clean = detect_repository_drift(ledger, {"demo": repo}, expected_ref="HEAD")
    assert clean["valid"] is True
    assert clean["checked_repositories"]["demo"]["actual_commit"] == commit

    mismatch_ledger = copy.deepcopy(ledger)
    mismatch_ledger["repositories"][0]["main_commit"] = "0" * 40
    mismatch = detect_repository_drift(mismatch_ledger, {"demo": repo}, expected_ref="HEAD")
    assert mismatch["valid"] is False
    assert "main_commit_mismatch:demo" in mismatch["errors"]

    ancestor_ledger = copy.deepcopy(ledger)
    ancestor_ledger["repositories"][0]["commit_match_policy"] = "ancestor"
    assert detect_repository_drift(ancestor_ledger, {"demo": repo}, expected_ref="HEAD")["valid"] is True

    (repo / "README.md").write_text("dirty\n")
    dirty = detect_repository_drift(ledger, {"demo": repo}, expected_ref="HEAD")
    assert dirty["valid"] is False
    assert "dirty_worktree:demo" in dirty["errors"]

    missing = detect_repository_drift(ledger, {"demo": tmp_path / "missing"}, expected_ref="HEAD")
    assert missing["valid"] is False
    assert "missing_repo:demo" in missing["errors"]
