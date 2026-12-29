from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from neural_geometry.artifact_lineage import audit_local_lab_lineage
from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.lineage_disposition import (
    GATE_IDS,
    NOT_EVALUATED_QUARANTINED,
    build_lineage_disposition,
    build_retrospective_family_disposition_matrix,
    validate_lineage_disposition,
    validate_retrospective_family_disposition_matrix,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
COMMITTED_DISPOSITION_PATH = REPO_ROOT / "protocols/governance/pythia_cyclic_legacy_disposition_v1.json"
COMMITTED_FAMILY_MATRIX_PATH = (
    REPO_ROOT / "protocols/governance/pythia_cyclic_family_disposition_matrix_v1.json"
)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_payload(root: Path, *, model_key: str, revision: str, run_id: str, manifest_id: str) -> None:
    run_root = root / f"{model_key}-payload"
    plan = run_root / "cyclic_benchmark_execution_plan.json"
    write_json(
        plan,
        {
            "schema_version": "sno.cyclic_benchmark_execution_plan.v0",
            "benchmark_id": "cyclic_test_v0",
            "run_manifest_id": manifest_id,
            "model_ref": {"model_key": model_key, "model_revision": revision},
            "frame_policy": {
                "layer_indices": [1, 2],
                "token_position": "final_token",
                "aggregation": "mean_final_token_state",
                "distance_metrics": ["cosine_distance", "euclidean_distance"],
            },
        },
    )
    write_json(
        run_root / "payload_run_summary.json",
        {
            "schema_version": "sno.cyclic_benchmark_payload_run_summary.v0",
            "benchmark_id": "cyclic_test_v0",
            "run_id": run_id,
            "run_manifest_id": manifest_id,
            "plan_path": str(plan),
            "artifacts": {
                "activation": {"sha256": "a" * 64},
                "behavior": {"sha256": "b" * 64},
                "metric_bundle": {"sha256": "c" * 64},
            },
        },
    )


def build_legacy_audit(root: Path, *, include_third: bool = False) -> dict[str, object]:
    write_payload(root, model_key="pythia70m", revision="a" * 40, run_id="run_70m", manifest_id="shared")
    write_payload(root, model_key="pythia410m", revision="b" * 40, run_id="run_410m", manifest_id="shared")
    if include_third:
        write_payload(root, model_key="pythia1b", revision="c" * 40, run_id="run_1b", manifest_id="shared")
    return audit_local_lab_lineage(root)


def build_stage1_audit(root: Path) -> dict[str, object]:
    model_revisions = {
        "pythia70m": "1" * 40,
        "pythia160m": "2" * 40,
        "pythia410m": "3" * 40,
        "pythia1b": "4" * 40,
        "pythia1_4b": "5" * 40,
        "pythia2_8b": "6" * 40,
        "pythia6_9b": "7" * 40,
        "pythia12b": "8" * 40,
    }
    for model_key, revision in model_revisions.items():
        manifest_id = "historical_6_9b" if model_key == "pythia6_9b" else "shared_legacy_manifest"
        write_payload(
            root,
            model_key=model_key,
            revision=revision,
            run_id=f"run_{model_key}",
            manifest_id=manifest_id,
        )
    return audit_local_lab_lineage(root)


def sample_historical_gate_report() -> dict[str, object]:
    statuses = {
        "G1_CONTRACT_INTEGRITY": "PASS",
        "G2_SPLIT_ISOLATION": "PASS",
        "G3_CONTROL_EXPECTATIONS": "FAIL",
        "G4_STATISTICAL_VALIDITY": "PASS",
        "G5_TOPOLOGY_VALIDITY": "FAIL",
        "G6_REPORT_COMPLETENESS": "PASS",
        "G7_CLAIM_BOUNDARY": "PASS",
    }
    return {
        "schema_version": "sno.gate_report.v0",
        "gate_report_id": "gate_report_fixture_v0",
        "benchmark_id": "cyclic_test_v0",
        "evidence_class": "BENCHMARK_GATE_REPORT_COMPUTED",
        "claim_classification": "computed_gate_report_not_benchmark_claim",
        "overall_status": "FAIL",
        "human_review_required": True,
        "gate_results": [
            {
                "gate_id": gate_id,
                "gate_name": gate_id,
                "threshold": "fixture threshold",
                "observed_value": "fixture observation",
                "status": statuses[gate_id],
                "justification": "fixture justification",
                "blocks_claims": True,
            }
            for gate_id in GATE_IDS
        ],
        "limitations": ["fixture historical report remains exploratory and claim-blocking"],
    }


def build_stage1_matrix_fixture(tmp_path: Path) -> tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object]]:
    audit = build_stage1_audit(tmp_path / "runs")
    historical_lineage_id = next(
        str(row["lineage_id"])
        for row in audit["payloads"]
        if row["model_key"] == "pythia6_9b"
    )
    disposition = build_lineage_disposition(
        audit,
        registry_id="fixture_stage1_disposition_v1",
        historical_regression_lineage_ids=[historical_lineage_id],
    )
    gate_report = sample_historical_gate_report()
    matrix = build_retrospective_family_disposition_matrix(
        audit,
        disposition,
        gate_report,
        historical_gate_report_sha256="9" * 64,
        historical_gate_report_uri="lab://fixture/gate_report.json",
        matrix_id="fixture_stage1_family_disposition_v1",
    )
    return audit, disposition, gate_report, matrix


def test_exact_coverage_quarantine_unblocks_stage1_entry_without_bulk_gating(tmp_path: Path) -> None:
    audit = build_legacy_audit(tmp_path)
    historical_id = audit["payloads"][0]["lineage_id"]
    registry = build_lineage_disposition(
        audit,
        registry_id="fixture_legacy_disposition_v1",
        historical_regression_lineage_ids=[historical_id],
    )

    validation = validate_lineage_disposition(audit, registry)

    assert validation["valid"] is True
    assert validation["stage1_lineage_entry_condition_satisfied"] is True
    assert validation["admitted_for_retrospective_gating_count"] == 0
    assert validation["quarantined_exploratory_only_count"] == 2
    assert validation["ready_for_bulk_gating"] is False
    assert all(entry["scientific_claim_authorized"] is False for entry in registry["entries"])
    assert all(entry["family_aggregation_authorized"] is False for entry in registry["entries"])


def test_committed_legacy_disposition_is_frozen_and_claim_blocking() -> None:
    registry = load_json_object(COMMITTED_DISPOSITION_PATH)

    assert canonical_json_sha256(registry) == "de9e6804f5d4fb3e17e3d6aaf72fd207378acbb39b7a3df63f21a53b126550c8"
    assert registry["summary"] == {
        "admitted_for_retrospective_gating_count": 0,
        "extraneous_count": 0,
        "payload_count": 8,
        "quarantined_exploratory_only_count": 8,
        "ready_for_bulk_gating": False,
        "stage1_lineage_entry_condition_satisfied": True,
        "unresolved_count": 0,
    }
    assert all(entry["disposition_status"] == "quarantined_exploratory_only" for entry in registry["entries"])
    assert all(entry["retrospective_gating_authorized"] is False for entry in registry["entries"])
    assert all(entry["family_aggregation_authorized"] is False for entry in registry["entries"])
    assert all(entry["scientific_claim_authorized"] is False for entry in registry["entries"])


def test_committed_stage1_family_matrix_is_frozen_and_closes_only_by_exclusion() -> None:
    disposition = load_json_object(COMMITTED_DISPOSITION_PATH)
    matrix = load_json_object(COMMITTED_FAMILY_MATRIX_PATH)

    assert canonical_json_sha256(matrix) == "6e5dc8bcb5f4b723221cdfa6ca60b3798aed3bee25ac7d3b40b65dda713da4c4"
    validation = validate_retrospective_family_disposition_matrix(disposition, matrix)

    assert validation["valid"] is True
    assert validation["stage1_retrospective_closure_satisfied"] is True
    assert validation["quarantined_exploratory_only_count"] == 8
    assert validation["excluded_from_aggregate_count"] == 8
    assert validation["historical_failed_gate_report_count"] == 1
    assert validation["historical_gate_report_validated"] is False


def test_committed_stage1_family_matrix_offline_validation_rejects_digest_drift() -> None:
    disposition = load_json_object(COMMITTED_DISPOSITION_PATH)
    matrix = copy.deepcopy(load_json_object(COMMITTED_FAMILY_MATRIX_PATH))
    matrix["source"]["audit_sha256"] = "0" * 64

    validation = validate_retrospective_family_disposition_matrix(disposition, matrix)

    assert validation["valid"] is False
    assert "family_matrix_canonical_digest_mismatch" in validation["errors"]


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        (lambda registry: registry["entries"].pop(), "missing_disposition_subjects"),
        (
            lambda registry: registry["entries"][0].__setitem__("disposition_subject_sha256", "0" * 64),
            "extraneous_disposition_subjects",
        ),
        (
            lambda registry: registry["entries"][0].__setitem__("retrospective_gating_authorized", True),
            "retrospective_gating_authorization_mismatch",
        ),
        (
            lambda registry: registry["entries"][0].__setitem__("family_aggregation_authorized", True),
            "family_aggregation_authorized_must_be_false",
        ),
        (lambda registry: registry["entries"][0].__setitem__("reason_codes", []), "reason_codes_mismatch"),
        (
            lambda registry: registry.__setitem__("historical_regression_reference_lineage_ids", [{"bad": True}]),
            "invalid_historical_regression_reference_lineage_ids",
        ),
    ],
)
def test_disposition_validation_fails_closed(
    tmp_path: Path,
    mutation,  # type: ignore[no-untyped-def]
    expected_error: str,
) -> None:
    audit = build_legacy_audit(tmp_path)
    registry = build_lineage_disposition(audit, registry_id="fixture_legacy_disposition_v1")
    mutation(registry)

    validation = validate_lineage_disposition(audit, registry)

    assert validation["valid"] is False
    assert validation["stage1_lineage_entry_condition_satisfied"] is False
    assert any(error.endswith(expected_error) for error in validation["errors"])


def test_new_unregistered_payload_reblocks_stage1_entry(tmp_path: Path) -> None:
    initial_audit = build_legacy_audit(tmp_path / "initial")
    registry = build_lineage_disposition(initial_audit, registry_id="fixture_legacy_disposition_v1")
    expanded_audit = build_legacy_audit(tmp_path / "expanded", include_third=True)

    validation = validate_lineage_disposition(expanded_audit, registry)

    assert validation["valid"] is False
    assert validation["stage1_lineage_entry_condition_satisfied"] is False
    assert "source_audit_subject_set_sha256_mismatch" in validation["errors"]
    assert "missing_disposition_subjects" in validation["errors"]


def test_disposition_cli_exits_nonzero_with_structured_output(tmp_path: Path) -> None:
    audit = build_legacy_audit(tmp_path / "runs")
    registry = build_lineage_disposition(audit, registry_id="fixture_legacy_disposition_v1")
    registry["entries"].pop()
    audit_path = tmp_path / "audit.json"
    registry_path = tmp_path / "registry.json"
    write_json(audit_path, audit)
    write_json(registry_path, registry)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_geometry.lineage_disposition",
            "--audit",
            str(audit_path),
            "--disposition",
            str(registry_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )

    assert completed.returncode == 1
    assert json.loads(completed.stdout)["valid"] is False
    assert completed.stderr == ""


def test_disposition_cli_rejects_historical_report_without_family_matrix(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_geometry.lineage_disposition",
            "--audit",
            str(tmp_path / "unused_audit.json"),
            "--disposition",
            str(tmp_path / "unused_disposition.json"),
            "--historical-gate-report",
            str(tmp_path / "unused_gate_report.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )

    assert completed.returncode == 2
    assert "--historical-gate-report requires --family-matrix" in completed.stderr


def test_subject_or_artifact_drift_is_rejected(tmp_path: Path) -> None:
    audit = build_legacy_audit(tmp_path)
    registry = build_lineage_disposition(audit, registry_id="fixture_legacy_disposition_v1")
    drifted = copy.deepcopy(audit)
    drifted["payloads"][0]["artifact_hashes"]["activation"] = "d" * 64

    validation = validate_lineage_disposition(drifted, registry)

    assert validation["valid"] is False
    assert "invalid_source_lineage_audit" in validation["errors"]


def test_stage1_family_matrix_closes_by_exact_exclusion_without_cross_model_gate_inference(
    tmp_path: Path,
) -> None:
    audit, disposition, gate_report, matrix = build_stage1_matrix_fixture(tmp_path)

    validation = validate_retrospective_family_disposition_matrix(
        disposition,
        matrix,
        audit=audit,
        historical_gate_report=gate_report,
        historical_gate_report_sha256="9" * 64,
        require_live_sources=True,
    )

    assert validation["valid"] is True
    assert validation["stage1_retrospective_closure_satisfied"] is True
    assert validation["payload_count"] == 8
    assert validation["quarantined_exploratory_only_count"] == 8
    assert validation["manifest_collision_payload_count"] == 7
    assert validation["excluded_from_aggregate_count"] == 8
    historical = next(row for row in matrix["rows"] if row["model_key"] == "pythia6_9b")
    assert historical["gate_report"]["failed_gate_ids"] == [
        "G3_CONTROL_EXPECTATIONS",
        "G5_TOPOLOGY_VALIDITY",
    ]
    for row in matrix["rows"]:
        if row["model_key"] == "pythia6_9b":
            continue
        assert row["gate_report"]["availability"] == "unavailable_not_recomputed"
        assert row["gate_report"]["failed_gate_ids"] == []
        assert {item["status"] for item in row["gate_report"]["gate_results"]} == {
            NOT_EVALUATED_QUARANTINED
        }


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        (lambda matrix: matrix["rows"].pop(), "matrix_subject_coverage_mismatch"),
        (
            lambda matrix: matrix["rows"][0].__setitem__("aggregate_conclusion_included", True),
            "aggregate_conclusion_included_must_be_false",
        ),
        (
            lambda matrix: matrix["rows"][0]["gate_report"]["gate_results"][0].__setitem__(
                "status", "FAIL"
            ),
            "missing_gate_must_remain_not_evaluated",
        ),
        (
            lambda matrix: matrix["historical_gate_report_attestation"].__setitem__("failed_gate_ids", []),
            "historical_failed_gate_ids_mismatch",
        ),
        (
            lambda matrix: matrix["rows"][0]["gate_report"].__setitem__(
                "activations", [[1.0, 2.0]]
            ),
            "gate_report_unexpected_keys",
        ),
        (
            lambda matrix: matrix["rows"][0].__setitem__("family_pattern_passed", True),
            "matrix_row_0_unexpected_keys",
        ),
        (
            lambda matrix: matrix["rows"][0]["gate_report"]["gate_results"].append(
                copy.deepcopy(matrix["rows"][0]["gate_report"]["gate_results"][0])
            ),
            "gate_coverage_mismatch",
        ),
        (
            lambda matrix: matrix.__setitem__("prompt_text", "must never be indexed"),
            "prohibited_raw_payload_keys_present",
        ),
    ],
)
def test_stage1_family_matrix_validator_fails_closed(
    tmp_path: Path,
    mutation,  # type: ignore[no-untyped-def]
    expected_error: str,
) -> None:
    audit, disposition, gate_report, matrix = build_stage1_matrix_fixture(tmp_path)
    mutation(matrix)

    validation = validate_retrospective_family_disposition_matrix(
        disposition,
        matrix,
        audit=audit,
        historical_gate_report=gate_report,
        historical_gate_report_sha256="9" * 64,
        require_live_sources=True,
    )

    assert validation["valid"] is False
    assert any(error.endswith(expected_error) for error in validation["errors"])


def test_stage1_family_matrix_rejects_historical_row_status_and_failure_list_tampering(
    tmp_path: Path,
) -> None:
    audit, disposition, gate_report, matrix = build_stage1_matrix_fixture(tmp_path)
    historical = next(row for row in matrix["rows"] if row["model_key"] == "pythia6_9b")
    historical["gate_report"]["overall_status"] = "PASS"
    historical["gate_report"]["failed_gate_ids"] = []
    matrix["summary"]["historical_failed_gate_report_count"] = 0

    validation = validate_retrospective_family_disposition_matrix(
        disposition,
        matrix,
        audit=audit,
        historical_gate_report=gate_report,
        historical_gate_report_sha256="9" * 64,
        require_live_sources=True,
    )

    assert validation["valid"] is False
    assert any(error.endswith("historical_overall_status_mismatch") for error in validation["errors"])
    assert any(error.endswith("historical_failed_gate_ids_mismatch") for error in validation["errors"])


def test_stage1_family_matrix_rejects_failed_or_attested_unavailable_row(tmp_path: Path) -> None:
    audit, disposition, gate_report, matrix = build_stage1_matrix_fixture(tmp_path)
    unavailable = next(row for row in matrix["rows"] if row["model_key"] != "pythia6_9b")
    unavailable["gate_report"]["attestation_id"] = "forged_unavailable_attestation"
    unavailable["gate_report"]["overall_status"] = "FAIL"
    matrix["summary"]["historical_failed_gate_report_count"] = 2

    validation = validate_retrospective_family_disposition_matrix(
        disposition,
        matrix,
        audit=audit,
        historical_gate_report=gate_report,
        historical_gate_report_sha256="9" * 64,
        require_live_sources=True,
    )

    assert validation["valid"] is False
    assert any(
        error.endswith("unavailable_gate_attestation_id_must_be_null")
        for error in validation["errors"]
    )
    assert any(
        error.endswith("unavailable_gate_overall_status_must_be_null")
        for error in validation["errors"]
    )


def test_stage1_family_matrix_rejects_unknown_historical_gate_status_offline(tmp_path: Path) -> None:
    _, disposition, _, matrix = build_stage1_matrix_fixture(tmp_path)
    historical = next(row for row in matrix["rows"] if row["model_key"] == "pythia6_9b")
    attestation_g3 = next(
        gate
        for gate in matrix["historical_gate_report_attestation"]["gate_results"]
        if gate["gate_id"] == "G3_CONTROL_EXPECTATIONS"
    )
    row_g3 = next(
        gate
        for gate in historical["gate_report"]["gate_results"]
        if gate["gate_id"] == "G3_CONTROL_EXPECTATIONS"
    )
    attestation_g3["status"] = "BANANA"
    row_g3["status"] = "BANANA"

    validation = validate_retrospective_family_disposition_matrix(disposition, matrix)

    assert validation["valid"] is False
    assert "historical_gate_status_mismatch" in validation["errors"]


def test_stage1_family_matrix_rejects_live_audit_and_gate_report_hash_drift(tmp_path: Path) -> None:
    audit, disposition, gate_report, matrix = build_stage1_matrix_fixture(tmp_path)
    drifted_audit = copy.deepcopy(audit)
    drifted_audit["payloads"][0]["invalid_confirmatory_provenance"].append("new_runtime_gap")

    validation = validate_retrospective_family_disposition_matrix(
        disposition,
        matrix,
        audit=drifted_audit,
        historical_gate_report=gate_report,
        historical_gate_report_sha256="8" * 64,
        require_live_sources=True,
    )

    assert validation["valid"] is False
    assert "invalid_live_disposition_sources" in validation["errors"]
    assert "audit_sha256_mismatch" in validation["errors"]
    assert "historical_gate_report_sha256_mismatch" in validation["errors"]
    assert validation["live_audit_validated"] is False
    assert validation["historical_gate_report_validated"] is False
