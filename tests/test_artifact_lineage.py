from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.artifact_lineage import (
    audit_local_lab_lineage,
    audit_main,
    build_lineage_contract,
    validate_audit_main,
    validate_lineage_audit,
    validate_lineage_contract,
)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_payload(
    root: Path,
    *,
    model_key: str,
    revision: str,
    run_id: str,
    run_manifest_id: str,
    complete_provenance: bool,
) -> None:
    run_root = root / f"{model_key}-payload"
    plan_path = run_root / "cyclic_benchmark_execution_plan.json"
    write_json(
        plan_path,
        {
            "schema_version": "sno.cyclic_benchmark_execution_plan.v0",
            "benchmark_id": "cyclic_test_v0",
            "run_manifest_id": run_manifest_id,
            "model_ref": {"model_key": model_key, "model_revision": revision},
            "frame_policy": {"layers": [1, 2], "token_position": "final_token"},
        },
    )
    summary: dict[str, object] = {
        "schema_version": "sno.cyclic_benchmark_payload_run_summary.v0",
        "benchmark_id": "cyclic_test_v0",
        "run_id": run_id,
        "run_manifest_id": run_manifest_id,
        "plan_path": str(plan_path),
        "artifacts": {
            "activation": {"sha256": "a" * 64},
            "behavior": {"sha256": "b" * 64},
            "metric_bundle": {"sha256": "c" * 64},
        },
    }
    if complete_provenance:
        summary.update(
            {
                "origin_git_commit": "d" * 40,
                "worktree_dirty": False,
                "uv_lock_sha256": "e" * 64,
                "runtime_versions": {"python": "3.11"},
                "hardware": {"device": "mps"},
            }
        )
    write_json(run_root / "payload_run_summary.json", summary)


def test_lineage_id_changes_with_model_and_validates() -> None:
    common = {
        "benchmark_id": "cyclic_test_v0",
        "protocol_version": "protocol_v1",
        "model_revision": "a" * 40,
        "frame_policy": {"layers": [1, 2]},
        "run_id": "run_test",
    }
    first = build_lineage_contract(model_key="pythia70m", **common)
    second = build_lineage_contract(model_key="pythia410m", **common)

    assert first["lineage_id"] != second["lineage_id"]
    assert validate_lineage_contract(first)["valid"] is True


def test_lineage_contract_rejects_identity_drift() -> None:
    lineage = build_lineage_contract(
        benchmark_id="cyclic_test_v0",
        protocol_version="protocol_v1",
        model_key="pythia70m",
        model_revision="a" * 40,
        frame_policy={"layers": [1, 2]},
        run_id="run_test",
    )
    lineage["identity"]["model_key"] = "pythia410m"

    validation = validate_lineage_contract(lineage)

    assert validation["valid"] is False
    assert "identity_sha256_mismatch" in validation["errors"]
    assert "lineage_id_mismatch" in validation["errors"]


def test_lab_audit_detects_manifest_collision_and_missing_provenance(tmp_path: Path) -> None:
    write_payload(
        tmp_path,
        model_key="pythia70m",
        revision="a" * 40,
        run_id="run_70m",
        run_manifest_id="shared_manifest",
        complete_provenance=False,
    )
    write_payload(
        tmp_path,
        model_key="pythia410m",
        revision="b" * 40,
        run_id="run_410m",
        run_manifest_id="shared_manifest",
        complete_provenance=True,
    )

    audit = audit_local_lab_lineage(tmp_path)
    validation = validate_lineage_audit(audit)

    assert validation["valid"] is True
    assert audit["summary"]["payload_count"] == 2
    assert audit["summary"]["lineage_id_count"] == 2
    assert audit["summary"]["manifest_collision_group_count"] == 1
    assert audit["summary"]["ready_for_bulk_gating"] is False
    assert all(row["manifest_id_collision"] is True for row in audit["payloads"])
    assert all(row["classification"] == "legacy_exploratory_requires_provenance_review" for row in audit["payloads"])
    assert all(row["identity_contract_valid"] is True for row in audit["payloads"])
    assert all(len(row["identity_sha256"]) == 64 for row in audit["payloads"])
    assert all(len(row["artifact_set_sha256"]) == 64 for row in audit["payloads"])
    assert all(len(row["disposition_subject_sha256"]) == 64 for row in audit["payloads"])


def test_lab_audit_cli_is_read_only_over_payloads(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scan_root = tmp_path / "runs"
    write_payload(
        scan_root,
        model_key="pythia70m",
        revision="a" * 40,
        run_id="run_70m",
        run_manifest_id="manifest_70m",
        complete_provenance=True,
    )
    summary_path = scan_root / "pythia70m-payload" / "payload_run_summary.json"
    before = summary_path.read_bytes()
    output = tmp_path / "audit" / "lineage_audit.json"

    audit_main(["--repo-root", str(Path.cwd()), "--scan-root", str(scan_root), "--output", str(output)])
    validate_audit_main(["--audit", str(output)])

    assert summary_path.read_bytes() == before
    assert json.loads(output.read_text())["summary"]["ready_for_bulk_gating"] is True
    assert capsys.readouterr().out.count('"valid": true') == 2


def test_lab_audit_rejects_present_but_invalid_provenance(tmp_path: Path) -> None:
    write_payload(
        tmp_path,
        model_key="pythia70m",
        revision="a" * 40,
        run_id="run_70m",
        run_manifest_id="shared_manifest",
        complete_provenance=True,
    )
    write_payload(
        tmp_path,
        model_key="pythia410m",
        revision="b" * 40,
        run_id="run_410m",
        run_manifest_id="shared_manifest",
        complete_provenance=True,
    )
    summary_path = tmp_path / "pythia70m-payload" / "payload_run_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["origin_git_commit"] = "unknown"
    summary["runtime_versions"] = {}
    write_json(summary_path, summary)

    audit = audit_local_lab_lineage(tmp_path)

    row = next(row for row in audit["payloads"] if row["model_key"] == "pythia70m")
    assert row["classification"] == "legacy_exploratory_requires_provenance_review"
    assert row["invalid_confirmatory_provenance"] == ["origin_git_commit", "runtime_versions"]


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        (lambda audit: audit["summary"].__setitem__("lineage_id_count", 999), "audit_summary_mismatch"),
        (
            lambda audit: audit["payloads"][0].__setitem__("classification", "eligible_for_retrospective_gating"),
            "classification_mismatch",
        ),
        (lambda audit: audit["payloads"][0].__setitem__("manifest_id_collision", False), "manifest_collision_flag_mismatch"),
        (lambda audit: audit.__setitem__("manifest_collision_groups", []), "manifest_collision_groups_mismatch"),
        (
            lambda audit: audit["payloads"][0].__setitem__("artifact_set_sha256", "0" * 64),
            "artifact_set_sha256_mismatch",
        ),
        (lambda audit: audit["payloads"][0].__setitem__("lineage_id", {"malformed": True}), "invalid_lineage_ids"),
    ],
)
def test_lineage_audit_validation_fails_closed_on_tampering(
    tmp_path: Path,
    mutation,  # type: ignore[no-untyped-def]
    expected_error: str,
) -> None:
    write_payload(
        tmp_path,
        model_key="pythia70m",
        revision="a" * 40,
        run_id="run_70m",
        run_manifest_id="shared_manifest",
        complete_provenance=True,
    )
    write_payload(
        tmp_path,
        model_key="pythia410m",
        revision="b" * 40,
        run_id="run_410m",
        run_manifest_id="shared_manifest",
        complete_provenance=True,
    )
    audit = audit_local_lab_lineage(tmp_path)
    mutation(audit)

    validation = validate_lineage_audit(audit)

    assert validation["valid"] is False
    assert any(error.endswith(expected_error) for error in validation["errors"])
