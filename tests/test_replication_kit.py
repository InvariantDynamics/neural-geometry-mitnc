from __future__ import annotations

import copy
import hashlib
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any, Callable

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.replication_kit import (
    KIT_BUILD_REPORT_SCHEMA_VERSION,
    KIT_CLAIM_CLASSIFICATION,
    KIT_EVIDENCE_CLASS,
    KIT_SCHEMA_VERSION,
    KIT_SPEC_SCHEMA_VERSION,
    KIT_VALIDATION_SCHEMA_VERSION,
    REQUIRED_BOUNDARY,
    SELF_BUILT_EVIDENCE_STAGES,
    build_replication_kit,
    main,
    validate_main,
    validate_replication_kit,
    validate_replication_kit_spec,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "protocols/governance/replication_kit_spec_v1.json"
METRIC_CONTRACT_REL = "protocols/metric_contracts/sno_formal_metrics_v1.json"
REFERENCE_FIXTURE_REL = "tests/fixtures/formal_metrics/valid_reference_v1.json"
EXPECTED_REFERENCE_VALUES = {
    "PSE_v1": 0.0,
    "PS_v1": 1.0,
    "SO_v1": 1.0,
    "LGD_v1": 0.0,
    "LGDisc_v1": 0.0,
}


def _git(repo: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def _create_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "replication-kit-test@example.com")
    _git(repo, "config", "user.name", "Replication Kit Test")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "protocols/metric_contracts").mkdir(parents=True)
    (repo / "tests/fixtures/formal_metrics").mkdir(parents=True)
    (repo / METRIC_CONTRACT_REL).write_text(
        json.dumps({"schema_version": "sno.formal_metric_protocol.v1"}) + "\n",
        encoding="utf-8",
    )
    fixture = {
        "metrics": {
            name: {"value": value} for name, value in EXPECTED_REFERENCE_VALUES.items()
        }
    }
    (repo / REFERENCE_FIXTURE_REL).write_text(
        json.dumps(fixture, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "initial")
    return repo


def _build_kit(tmp_path: Path, repo: Path, name: str) -> tuple[Path, dict[str, Any]]:
    kit_dir = tmp_path / name
    manifest = build_replication_kit(
        spec=load_json_object(SPEC_PATH),
        repo_root=repo,
        output_dir=kit_dir,
    )
    return kit_dir, manifest


def _load_manifest(kit_dir: Path) -> dict[str, Any]:
    return json.loads((kit_dir / "manifest.json").read_text(encoding="utf-8"))


def _write_manifest(kit_dir: Path, manifest: dict[str, Any]) -> None:
    (kit_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _reseal(kit_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    payload = {
        key: value
        for key, value in manifest.items()
        if key != "manifest_sha256"
    }
    payload["manifest_sha256"] = canonical_json_sha256(payload)
    _write_manifest(kit_dir, payload)
    return payload


def _rehash_kit_file(
    kit_dir: Path, manifest: dict[str, Any], relative_path: str
) -> None:
    content = (kit_dir / relative_path).read_bytes()
    for entry in manifest["files"]:
        if entry["path"] == relative_path:
            entry["size_bytes"] = len(content)
            entry["sha256"] = hashlib.sha256(content).hexdigest()
            return
    raise AssertionError(f"kit file not declared: {relative_path}")


def test_committed_spec_constants_and_validation() -> None:
    assert KIT_SPEC_SCHEMA_VERSION == "sno.replication_kit_spec.v1"
    assert KIT_SCHEMA_VERSION == "sno.replication_kit.v1"
    assert KIT_VALIDATION_SCHEMA_VERSION == "sno.replication_kit_validation.v1"
    assert KIT_BUILD_REPORT_SCHEMA_VERSION == "sno.replication_kit_build_report.v1"
    assert KIT_EVIDENCE_CLASS == "EXTERNAL_REPLICATION_AUTHORING_INPUTS"
    assert KIT_CLAIM_CLASSIFICATION == "replication_kit_not_scientific_evidence"
    assert SELF_BUILT_EVIDENCE_STAGES == ("E0", "E1", "E2")
    assert REQUIRED_BOUNDARY == {
        "execution_authorized": False,
        "local_self_attestation_accepted": False,
        "external_author_required": True,
        "required_disposition": "abstain",
        "replication_complete": False,
        "contains_claim_bearing_result": False,
    }

    spec = load_json_object(SPEC_PATH)
    validation = validate_replication_kit_spec(spec, repo_root=REPO_ROOT)

    assert validation["schema_version"] == KIT_SPEC_SCHEMA_VERSION
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["kit_id"] == "sno_formal_metrics_v1_replication_kit"
    assert spec["kit_version"] == "1.0.0"
    assert spec["claim"]["evidence_stage"] == "E1"
    assert spec["claim"]["external_replication_claimed"] is False
    assert spec["claim"]["is_scientific_evidence"] is False
    for source in spec["source_files"]:
        assert (REPO_ROOT / source["path"]).is_file()


def test_spec_rejects_evidence_and_claim_violations() -> None:
    base = load_json_object(SPEC_PATH)

    wrong_schema = copy.deepcopy(base)
    wrong_schema["schema_version"] = "sno.replication_kit_spec.v0"
    assert "invalid_schema_version" in validate_replication_kit_spec(
        wrong_schema, repo_root=REPO_ROOT
    )["errors"]

    bad_kit_id = copy.deepcopy(base)
    bad_kit_id["kit_id"] = "Invalid Kit ID"
    assert "invalid_kit_id" in validate_replication_kit_spec(
        bad_kit_id, repo_root=REPO_ROOT
    )["errors"]

    bad_version = copy.deepcopy(base)
    bad_version["kit_version"] = "1.0"
    assert "invalid_kit_version" in validate_replication_kit_spec(
        bad_version, repo_root=REPO_ROOT
    )["errors"]

    e4 = copy.deepcopy(base)
    e4["claim"]["evidence_stage"] = "E4"
    validation = validate_replication_kit_spec(e4, repo_root=REPO_ROOT)
    assert validation["valid"] is False
    assert "evidence_stage_not_eligible" in validation["errors"]

    external = copy.deepcopy(base)
    external["claim"]["external_replication_claimed"] = True
    assert "external_replication_claimed_must_be_false" in validate_replication_kit_spec(
        external, repo_root=REPO_ROOT
    )["errors"]

    scientific = copy.deepcopy(base)
    scientific["claim"]["is_scientific_evidence"] = True
    assert "scientific_evidence_must_be_false" in validate_replication_kit_spec(
        scientific, repo_root=REPO_ROOT
    )["errors"]

    empty_claim = copy.deepcopy(base)
    empty_claim["claim"]["claim_statement"] = ""
    assert "invalid_claim" in validate_replication_kit_spec(
        empty_claim, repo_root=REPO_ROOT
    )["errors"]


def test_spec_rejects_source_path_and_command_violations() -> None:
    base = load_json_object(SPEC_PATH)

    absolute_source = copy.deepcopy(base)
    absolute_source["source_files"][0]["path"] = "/etc/passwd"
    assert "invalid_source_files" in validate_replication_kit_spec(
        absolute_source, repo_root=REPO_ROOT
    )["errors"]

    escaping_source = copy.deepcopy(base)
    escaping_source["source_files"][0]["path"] = "../outside.json"
    assert "invalid_source_files" in validate_replication_kit_spec(
        escaping_source, repo_root=REPO_ROOT
    )["errors"]

    missing_source = copy.deepcopy(base)
    missing_source["source_files"][0]["path"] = "protocols/missing_file.json"
    assert "source_file_not_found:protocols/missing_file.json" in validate_replication_kit_spec(
        missing_source, repo_root=REPO_ROOT
    )["errors"]

    empty_commands = copy.deepcopy(base)
    empty_commands["commands"] = []
    assert "invalid_commands" in validate_replication_kit_spec(
        empty_commands, repo_root=REPO_ROOT
    )["errors"]

    authorize_command = copy.deepcopy(base)
    authorize_command["commands"][0]["command"] += " --authorize"
    validation = validate_replication_kit_spec(authorize_command, repo_root=REPO_ROOT)
    assert "command_contains_prohibited_token:formal_metrics_tests" in validation["errors"]

    unknown_prefix = copy.deepcopy(base)
    unknown_prefix["commands"][0]["command"] = "rm -rf tests"
    assert "command_not_allowlisted:formal_metrics_tests" in validate_replication_kit_spec(
        unknown_prefix, repo_root=REPO_ROOT
    )["errors"]

    bad_exit_code = copy.deepcopy(base)
    bad_exit_code["commands"][0]["expected_exit_code"] = 2
    assert "invalid_expected_exit_code:formal_metrics_tests" in validate_replication_kit_spec(
        bad_exit_code, repo_root=REPO_ROOT
    )["errors"]

    missing_rules = copy.deepcopy(base)
    missing_rules["independence_rules"] = []
    assert "missing_independence_rules" in validate_replication_kit_spec(
        missing_rules, repo_root=REPO_ROOT
    )["errors"]

    missing_stop = copy.deepcopy(base)
    missing_stop["stop_conditions"] = []
    assert "missing_stop_conditions" in validate_replication_kit_spec(
        missing_stop, repo_root=REPO_ROOT
    )["errors"]

    bad_policy = copy.deepcopy(base)
    del bad_policy["deprecation_policy"]["supersession"]
    assert "invalid_deprecation_policy" in validate_replication_kit_spec(
        bad_policy, repo_root=REPO_ROOT
    )["errors"]


def test_builder_and_validator_happy_path_is_deterministic(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)
    spec = load_json_object(SPEC_PATH)
    kit_one = tmp_path / "kit_one"
    kit_two = tmp_path / "kit_two"

    manifest_one = build_replication_kit(spec=spec, repo_root=repo, output_dir=kit_one)
    manifest_two = build_replication_kit(spec=spec, repo_root=repo, output_dir=kit_two)

    assert manifest_one == manifest_two
    assert (kit_one / "manifest.json").read_bytes() == (kit_two / "manifest.json").read_bytes()
    for relative in sorted(
        path.relative_to(kit_one).as_posix()
        for path in kit_one.rglob("*")
        if path.is_file()
    ):
        assert (kit_one / relative).read_bytes() == (kit_two / relative).read_bytes()

    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    unsealed = {
        key: value
        for key, value in manifest_one.items()
        if key != "manifest_sha256"
    }
    assert manifest_one["manifest_sha256"] == canonical_json_sha256(unsealed)
    assert manifest_one["schema_version"] == KIT_SCHEMA_VERSION
    assert manifest_one["evidence_class"] == KIT_EVIDENCE_CLASS
    assert manifest_one["claim_classification"] == KIT_CLAIM_CLASSIFICATION
    assert manifest_one["producer"] == {
        "repository": "neural-geometry",
        "producer_commit": head,
    }
    assert manifest_one["verifier_baseline"] == {
        "repository": "neural-geometry",
        "commit": head,
        "canonical_command_contract": "docs/validation.md",
    }
    assert manifest_one["boundary"] == REQUIRED_BOUNDARY
    assert manifest_one["expected_reference_values"] == EXPECTED_REFERENCE_VALUES
    assert (
        manifest_one["expected_reference_values_source"]
        == f"files/{REFERENCE_FIXTURE_REL}#metrics[*].value"
    )
    declared_paths = [entry["path"] for entry in manifest_one["files"]]
    assert declared_paths == sorted(declared_paths)
    assert declared_paths == [
        "README.md",
        f"files/{METRIC_CONTRACT_REL}",
        f"files/{REFERENCE_FIXTURE_REL}",
    ]
    readme = (kit_one / "README.md").read_text(encoding="utf-8")
    assert "ng-build-replication-kit" in readme or "abstain" in readme
    for command in spec["commands"]:
        assert command["command"] in readme

    validation = validate_replication_kit(kit_one, repo_root=repo)
    assert validation["schema_version"] == KIT_VALIDATION_SCHEMA_VERSION
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["kit_id"] == "sno_formal_metrics_v1_replication_kit"
    assert validation["file_count"] == 3
    assert validation["command_count"] == 2
    assert validation["evidence_stage"] == "E1"
    assert validation["external_replication_claimed"] is False
    assert validation["required_disposition"] == "abstain"
    assert validation["claim_classification"] == KIT_CLAIM_CLASSIFICATION
    assert validation["commands_executed"] is False
    assert validation["command_results"] == []


def test_builder_refuses_output_inside_repo(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)
    inside = repo / "kit-output"
    with pytest.raises(RuntimeError, match="refuse to write generated artifacts inside repo"):
        build_replication_kit(
            spec=load_json_object(SPEC_PATH),
            repo_root=repo,
            output_dir=inside,
        )
    assert not inside.exists()


def test_builder_refuses_existing_output_directory(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)
    existing = tmp_path / "existing-kit"
    existing.mkdir()
    with pytest.raises(RuntimeError, match="replication kit output directory must be absent"):
        build_replication_kit(
            spec=load_json_object(SPEC_PATH),
            repo_root=repo,
            output_dir=existing,
        )


def test_builder_refuses_untracked_source_file(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)
    untracked = repo / "protocols/metric_contracts/untracked.json"
    untracked.write_text("{}\n", encoding="utf-8")
    spec = load_json_object(SPEC_PATH)
    spec["source_files"].append(
        {"path": "protocols/metric_contracts/untracked.json", "role": "extra"}
    )
    with pytest.raises(
        ValueError,
        match="source_file_not_tracked:protocols/metric_contracts/untracked.json",
    ):
        build_replication_kit(
            spec=spec,
            repo_root=repo,
            output_dir=tmp_path / "kit",
        )


def test_builder_refuses_dirty_tracked_source_file(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)
    target = repo / METRIC_CONTRACT_REL
    target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=f"source_file_dirty:{METRIC_CONTRACT_REL}",
    ):
        build_replication_kit(
            spec=load_json_object(SPEC_PATH),
            repo_root=repo,
            output_dir=tmp_path / "kit",
        )


def test_builder_rejects_invalid_spec(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)
    spec = load_json_object(SPEC_PATH)
    spec["claim"]["evidence_stage"] = "E4"
    output = tmp_path / "kit"
    with pytest.raises(ValueError, match="evidence_stage_not_eligible"):
        build_replication_kit(spec=spec, repo_root=repo, output_dir=output)
    assert not output.exists()


def test_validator_rejects_file_content_missing_and_extra(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_content")
    copied_reference = kit_dir / "files" / REFERENCE_FIXTURE_REL
    copied_reference.write_text(
        copied_reference.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert (
        f"file_sha256_mismatch:files/{REFERENCE_FIXTURE_REL}"
        in validation["errors"]
    )

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_missing")
    (kit_dir / "files" / METRIC_CONTRACT_REL).unlink()
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert f"file_missing:files/{METRIC_CONTRACT_REL}" in validation["errors"]

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_extra")
    (kit_dir / "extra.txt").write_text("extra\n", encoding="utf-8")
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert "undeclared_kit_file:extra.txt" in validation["errors"]


def test_validator_rejects_manifest_tampering(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_sha_tamper")
    manifest = _load_manifest(kit_dir)
    manifest["manifest_sha256"] = "0" * 64
    _write_manifest(kit_dir, manifest)
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert "manifest_sha256_mismatch" in validation["errors"]

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_stage_tamper")
    manifest = _load_manifest(kit_dir)
    manifest["claim"]["evidence_stage"] = "E4"
    _reseal(kit_dir, manifest)
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert "evidence_stage_not_eligible" in validation["errors"]

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_boundary_tamper")
    manifest = _load_manifest(kit_dir)
    manifest["boundary"]["execution_authorized"] = True
    _reseal(kit_dir, manifest)
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert "invalid_boundary" in validation["errors"]

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_command_tamper")
    manifest = _load_manifest(kit_dir)
    manifest["commands"][0]["command"] += " --authorize"
    _reseal(kit_dir, manifest)
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert (
        "command_contains_prohibited_token:formal_metrics_tests"
        in validation["errors"]
    )

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_command_prefix_tamper")
    manifest = _load_manifest(kit_dir)
    manifest["commands"][0]["command"] = "rm -rf tests"
    _reseal(kit_dir, manifest)
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert "command_not_allowlisted:formal_metrics_tests" in validation["errors"]

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_exit_code_tamper")
    manifest = _load_manifest(kit_dir)
    manifest["commands"][0]["expected_exit_code"] = 3
    _reseal(kit_dir, manifest)
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert "invalid_expected_exit_code:formal_metrics_tests" in validation["errors"]

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_values_tamper")
    manifest = _load_manifest(kit_dir)
    manifest["expected_reference_values"]["PS_v1"] = 0.5
    _reseal(kit_dir, manifest)
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert "invalid_expected_reference_values" in validation["errors"]

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_manifest_shape_tamper")
    manifest = _load_manifest(kit_dir)
    manifest["files"] = []
    manifest["commands"] = []
    manifest["producer"]["producer_commit"] = "not-a-commit"
    manifest["verifier_baseline"]["canonical_command_contract"] = "README.md"
    manifest["deprecation_policy"]["versioning"] = ""
    _reseal(kit_dir, manifest)
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert "missing_files" in validation["errors"]
    assert "missing_commands" in validation["errors"]
    assert "invalid_producer_commit" in validation["errors"]
    assert "invalid_verifier_baseline" in validation["errors"]
    assert "invalid_deprecation_policy" in validation["errors"]


def test_validator_rejects_prohibited_marker_in_readme(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)
    kit_dir, _ = _build_kit(tmp_path, repo, "kit_marker")
    readme = kit_dir / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8") + "\nUnrelated note mentioning prompt_text.\n",
        encoding="utf-8",
    )
    manifest = _load_manifest(kit_dir)
    _rehash_kit_file(kit_dir, manifest, "README.md")
    _reseal(kit_dir, manifest)

    validation = validate_replication_kit(kit_dir, repo_root=repo)

    assert validation["valid"] is False
    assert "prohibited_marker:prompt_text" in validation["errors"]


def test_validator_handles_malformed_kits_without_raising(tmp_path: Path) -> None:
    missing = validate_replication_kit(tmp_path / "does_not_exist")
    assert missing["schema_version"] == KIT_VALIDATION_SCHEMA_VERSION
    assert missing["valid"] is False
    assert missing["errors"] == ["missing_manifest"]
    assert missing["commands_executed"] is False
    assert missing["command_results"] == []

    invalid_json = tmp_path / "invalid_json"
    invalid_json.mkdir()
    (invalid_json / "manifest.json").write_text("{not json", encoding="utf-8")
    validation = validate_replication_kit(invalid_json)
    assert validation["valid"] is False
    assert validation["errors"] == ["invalid_manifest_json"]

    non_object = tmp_path / "non_object"
    non_object.mkdir()
    (non_object / "manifest.json").write_text("[]\n", encoding="utf-8")
    validation = validate_replication_kit(non_object)
    assert validation["valid"] is False
    assert validation["errors"] == ["invalid_manifest_json"]

    weird = tmp_path / "weird"
    weird.mkdir()
    (weird / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 5,
                "kit_id": [],
                "kit_version": [],
                "claim": [],
                "boundary": [],
                "files": "not-a-list",
                "commands": {"not": "a-list"},
                "producer": [],
                "verifier_baseline": [],
                "deprecation_policy": [],
                "manifest_sha256": [],
            }
        ),
        encoding="utf-8",
    )
    validation = validate_replication_kit(weird)
    assert validation["valid"] is False
    assert "invalid_schema_version" in validation["errors"]
    assert "invalid_kit_id" in validation["errors"]
    assert "invalid_claim" in validation["errors"]
    assert "invalid_boundary" in validation["errors"]
    assert "missing_files" in validation["errors"]
    assert "missing_commands" in validation["errors"]
    assert "invalid_producer_commit" in validation["errors"]
    assert "invalid_verifier_baseline" in validation["errors"]
    assert "invalid_deprecation_policy" in validation["errors"]
    assert "invalid_manifest_sha256" in validation["errors"]


def test_validator_run_commands_uses_injected_runner(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)
    kit_dir, manifest = _build_kit(tmp_path, repo, "kit_run")
    calls: list[tuple[list[str], Path]] = []

    def passing_runner(
        argv: list[str], cwd: Path
    ) -> subprocess.CompletedProcess[str]:
        calls.append((list(argv), cwd))
        return subprocess.CompletedProcess(argv, 0, "", "")

    validation = validate_replication_kit(
        kit_dir,
        repo_root=repo,
        run_commands=True,
        command_runner=passing_runner,
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["commands_executed"] is True
    assert len(validation["command_results"]) == len(manifest["commands"])
    assert [call[0] for call in calls] == [
        shlex.split(command["command"]) for command in manifest["commands"]
    ]
    assert all(call[1] == repo.resolve() for call in calls)
    assert all(item["matched"] is True for item in validation["command_results"])

    def failing_runner(
        argv: list[str], cwd: Path
    ) -> subprocess.CompletedProcess[str]:
        returncode = 1 if "pytest" in argv else 0
        return subprocess.CompletedProcess(argv, returncode, "", "")

    failing = validate_replication_kit(
        kit_dir,
        repo_root=repo,
        run_commands=True,
        command_runner=failing_runner,
    )
    assert failing["valid"] is False
    assert "command_exit_code_mismatch:formal_metrics_tests" in failing["errors"]
    assert failing["commands_executed"] is True
    assert failing["command_results"][0]["matched"] is False
    assert failing["command_results"][1]["matched"] is True


def test_validator_run_commands_rejects_repo_head_mismatch(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)
    kit_dir, _ = _build_kit(tmp_path, repo, "kit_head")
    _git(repo, "commit", "--allow-empty", "-q", "-m", "advance-head")

    def forbidden_runner(
        argv: list[str], cwd: Path
    ) -> subprocess.CompletedProcess[str]:
        raise AssertionError("commands must not run when repo HEAD differs")

    validation = validate_replication_kit(
        kit_dir,
        repo_root=repo,
        run_commands=True,
        command_runner=forbidden_runner,
    )

    assert validation["valid"] is False
    assert "repo_head_does_not_match_producer_commit" in validation["errors"]
    assert validation["commands_executed"] is False
    assert validation["command_results"] == []

    no_repo = validate_replication_kit(
        kit_dir,
        run_commands=True,
        command_runner=forbidden_runner,
    )
    assert no_repo["valid"] is False
    assert "repo_root_required_for_command_execution" in no_repo["errors"]
    assert no_repo["commands_executed"] is False


def test_cli_build_and_validate_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _create_git_repo(tmp_path)
    spec_dir = repo / "protocols/governance"
    spec_dir.mkdir(parents=True)
    spec_path = spec_dir / "replication_kit_spec_v1.json"
    spec_path.write_text(
        (SPEC_PATH).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    kit_dir = tmp_path / "cli-kit"

    rc = main(
        [
            "--repo-root",
            str(repo),
            "--spec",
            "protocols/governance/replication_kit_spec_v1.json",
            "--output",
            str(kit_dir),
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == KIT_BUILD_REPORT_SCHEMA_VERSION
    assert report["built"] is True
    assert report["valid"] is True
    assert report["kit_dir"] == str(kit_dir)
    assert report["file_count"] == 3
    assert report["command_count"] == 2
    assert report["evidence_stage"] == "E1"
    assert report["boundary"] == REQUIRED_BOUNDARY
    assert report["validation"]["valid"] is True
    manifest = _load_manifest(kit_dir)
    assert report["manifest_sha256"] == manifest["manifest_sha256"]

    rc = validate_main(["--kit-dir", str(kit_dir)])
    assert rc == 0
    validation = json.loads(capsys.readouterr().out)
    assert validation["valid"] is True
    assert validation["kit_id"] == "sno_formal_metrics_v1_replication_kit"

    copied_reference = kit_dir / "files" / REFERENCE_FIXTURE_REL
    copied_reference.write_text(
        copied_reference.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_info:
        validate_main(["--kit-dir", str(kit_dir)])
    assert exc_info.value.code == 1
    tampered = json.loads(capsys.readouterr().out)
    assert tampered["valid"] is False
    assert (
        f"file_sha256_mismatch:files/{REFERENCE_FIXTURE_REL}"
        in tampered["errors"]
    )

    inside = repo / "inside-output"
    rc = main(
        [
            "--repo-root",
            str(repo),
            "--spec",
            "protocols/governance/replication_kit_spec_v1.json",
            "--output",
            str(inside),
        ]
    )
    assert rc == 1
    failure = json.loads(capsys.readouterr().out)
    assert failure["built"] is False
    assert failure["valid"] is False
    assert any("refuse to write generated artifacts inside repo" in error for error in failure["errors"])
    assert not inside.exists()


def test_validate_main_reports_malformed_kit_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty-kit"
    empty.mkdir()
    with pytest.raises(SystemExit) as exc_info:
        validate_main(["--kit-dir", str(empty)])
    assert exc_info.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == KIT_VALIDATION_SCHEMA_VERSION
    assert payload["valid"] is False
    assert payload["errors"] == ["missing_manifest"]


def test_validator_run_commands_fails_closed_when_kit_invalid(
    tmp_path: Path,
) -> None:
    repo = _create_git_repo(tmp_path)
    kit_dir, _ = _build_kit(tmp_path, repo, "kit_invalid_run")
    copied_reference = kit_dir / "files" / REFERENCE_FIXTURE_REL
    copied_reference.write_text(
        copied_reference.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )

    def forbidden_runner(
        argv: list[str], cwd: Path
    ) -> subprocess.CompletedProcess[str]:
        raise AssertionError("commands must not run when the kit is invalid")

    validation = validate_replication_kit(
        kit_dir,
        repo_root=repo,
        run_commands=True,
        command_runner=forbidden_runner,
    )

    assert validation["valid"] is False
    assert (
        f"file_sha256_mismatch:files/{REFERENCE_FIXTURE_REL}"
        in validation["errors"]
    )
    assert "commands_not_executed_kit_invalid" in validation["errors"]
    assert validation["commands_executed"] is False
    assert validation["command_results"] == []


def test_validator_rejects_unsorted_file_list(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)
    kit_dir, _ = _build_kit(tmp_path, repo, "kit_unsorted")
    manifest = _load_manifest(kit_dir)
    manifest["files"] = list(reversed(manifest["files"]))
    _reseal(kit_dir, manifest)

    validation = validate_replication_kit(kit_dir, repo_root=repo)

    assert validation["valid"] is False
    assert "file_list_not_sorted" in validation["errors"]


def test_validator_rejects_missing_author_instructions(tmp_path: Path) -> None:
    repo = _create_git_repo(tmp_path)

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_readme_role")
    manifest = _load_manifest(kit_dir)
    for entry in manifest["files"]:
        if entry["path"] == "README.md":
            entry["role"] = "not_author_instructions"
    _reseal(kit_dir, manifest)
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert "missing_author_instructions" in validation["errors"]

    kit_dir, _ = _build_kit(tmp_path, repo, "kit_readme_removed")
    manifest = _load_manifest(kit_dir)
    manifest["files"] = [
        entry for entry in manifest["files"] if entry["path"] != "README.md"
    ]
    (kit_dir / "README.md").unlink()
    _reseal(kit_dir, manifest)
    validation = validate_replication_kit(kit_dir, repo_root=repo)
    assert validation["valid"] is False
    assert "missing_author_instructions" in validation["errors"]


def test_validator_rejects_declared_path_outside_files_directory(
    tmp_path: Path,
) -> None:
    repo = _create_git_repo(tmp_path)
    kit_dir, _ = _build_kit(tmp_path, repo, "kit_outside_files")
    manifest = _load_manifest(kit_dir)
    original_path = f"files/{METRIC_CONTRACT_REL}"
    new_path = METRIC_CONTRACT_REL
    for entry in manifest["files"]:
        if entry["path"] == original_path:
            entry["path"] = new_path
    destination = kit_dir / new_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    (kit_dir / original_path).rename(destination)
    _reseal(kit_dir, manifest)

    validation = validate_replication_kit(kit_dir, repo_root=repo)

    assert validation["valid"] is False
    assert f"invalid_file_path:{new_path}" in validation["errors"]
