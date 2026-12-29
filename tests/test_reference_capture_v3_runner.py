from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

import neural_geometry.reference_capture_v3_runner as runner
from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.reference_capture_v3_contract import CONTRACT_PATH, EXPECTED_SHAPE
from neural_geometry.reference_capture_v3_runner import (
    FAILURE_FILES,
    MODEL_ID,
    MODEL_REVISION,
    SOURCE_WEIGHT_SHA256,
    SUCCESS_FILES,
    V3_CONTRACT_CANONICAL_SHA256,
    build_reference_capture_v3_runner_conformance,
    evaluate_reference_capture_v3_capture,
    validate_main,
    validate_reference_capture_v3_package,
    validate_reference_capture_v3_runner,
    write_reference_capture_v3_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _witness() -> np.ndarray:
    prompt = np.arange(8, dtype=np.float32)[:, None, None]
    layer = np.arange(3, dtype=np.float32)[None, :, None]
    hidden = np.arange(512, dtype=np.float32)[None, None, :]
    return (
        np.sin((prompt + 1) * (hidden + 1) * 0.017)
        + np.cos((layer + 1) * (hidden + 1) * 0.011)
        + prompt * 0.03
        + layer * 0.2
    ).astype("<f2")


def _summaries(source: np.ndarray) -> list[dict[str, object]]:
    return runner._synthetic_source_summaries(source)


def _asset(_: Path) -> dict[str, object]:
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_weight_sha256": SOURCE_WEIGHT_SHA256,
        "required_files_present": True,
    }


def _worker(
    source: np.ndarray,
    *,
    tokens: list[list[int]] | None = None,
    hidden: np.ndarray | None = None,
    fail: Exception | None = None,
):
    def work(_: Path, progress: dict[str, object]) -> dict[str, object]:
        progress["tokenizer_loaded"] = True
        progress["model_loaded"] = True
        progress["model_load_count"] = 1
        progress["forward_pass_count"] = 8
        if fail is not None:
            raise fail
        return {
            "tokens": tokens or [[100 + index, 200 + index] for index in range(8)],
            "source_f16": source,
            "hidden_f32": hidden if hidden is not None else source.astype("<f4"),
            "source_summaries": _summaries(source),
            "elapsed_seconds": 0.25,
        }

    return work


@pytest.fixture
def payload_free_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        runner, "_validate_runtime_versions", lambda: dict(runner.RUNTIME_VERSIONS)
    )


def _write_success(tmp_path: Path, payload_free_runtime: None) -> Path:
    source = _witness()
    return write_reference_capture_v3_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "success",
        authorized=True,
        asset_validator=_asset,
        capture_worker=_worker(source),
    )


def _refresh_manifest_row(output: Path, filename: str) -> None:
    manifest_path = output / "manifest.json"
    manifest = load_json_object(manifest_path)
    file_path = output / filename
    for row in manifest["files"]:
        if row["path"] == filename:
            row["sha256"] = runner._sha256_file(file_path)
            row["size_bytes"] = file_path.stat().st_size
            break
    write_json_object(manifest_path, manifest)


def test_runner_preflight_binds_frozen_contract_and_is_payload_free() -> None:
    contract = load_json_object(REPO_ROOT / CONTRACT_PATH)
    report = validate_reference_capture_v3_runner(contract)
    assert report["valid"] is True
    assert report["status"] == "REFERENCE_CAPTURE_V3_RUNNER_READY_EXECUTION_BLOCKED"
    assert report["v3_contract_canonical_sha256"] == V3_CONTRACT_CANONICAL_SHA256
    assert report["synthetic_gate_report"]["valid"] is True
    assert report["model_cache_read"] is False
    assert report["model_library_imported"] is False
    assert report["output_package_written"] is False
    assert report["execution_authorized"] is False


def test_missing_authorization_stops_before_paths_assets_worker_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def forbidden_expanduser(_: Path) -> Path:
        calls.append("path")
        raise AssertionError("path access must not occur")

    monkeypatch.setattr(Path, "expanduser", forbidden_expanduser)
    with pytest.raises(PermissionError, match="separate one-shot authority"):
        write_reference_capture_v3_package(
            repo_root=REPO_ROOT,
            model_snapshot=tmp_path / "missing-model",
            output_dir=tmp_path / "output",
            authorized=False,
            asset_validator=lambda _: calls.append("asset") or {},
            capture_worker=lambda _a, _b: calls.append("worker") or {},
        )
    assert calls == []
    assert not (tmp_path / "output").exists()


def test_healthy_synthetic_capture_writes_exact_atomic_success_package(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    assert {item.name for item in output.iterdir() if item.is_file()} == SUCCESS_FILES
    manifest = load_json_object(output / "manifest.json")
    adapter = load_json_object(output / "adapter_capture_manifest.json")
    receipt = load_json_object(output / "reference_capture_v3_receipt.json")
    assert manifest["status"] == "PASS_REFERENCE_CAPTURE_V3_SANITY"
    assert adapter["attention_implementation"] == "sdpa"
    assert adapter["raw_prompt_text_persisted"] is False
    assert receipt["gate_report"]["valid"] is True
    assert receipt["model_load_count"] == 1
    assert receipt["forward_pass_count"] == 8
    assert manifest["evidence_class"] == "SYNTHETIC_REFERENCE_CAPTURE_V3_TEST_ONLY"
    assert manifest["synthetic_test_package"] is True
    assert manifest["live_one_shot_result"] is False
    assert adapter["producer"] == "synthetic_injected_test_callbacks"
    assert adapter["backend_mode"] == "synthetic_test"
    assert receipt["synthetic_test_package"] is True
    source = np.fromfile(output / "source_hidden_states.f16le", dtype="<f2").reshape(EXPECTED_SHAPE)
    hidden = np.fromfile(output / "hidden_states.f32le", dtype="<f4").reshape(EXPECTED_SHAPE)
    assert np.array_equal(source.view("<u2"), hidden.astype("<f2").view("<u2"))
    assert np.array_equal(hidden, source.astype("<f4"))
    validation = validate_reference_capture_v3_package(output)
    assert validation["valid"] is True
    assert validation["synthetic_test_package"] is True
    assert validation["live_one_shot_result"] is False


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (
            lambda source, hidden, tokens: (source, hidden, [[]] + tokens[1:]),
            "FAIL_REFERENCE_CAPTURE_V3_TOKENIZATION_CONTRACT",
        ),
        (
            lambda source, hidden, tokens: (
                np.where(
                    np.indices(source.shape).sum(axis=0) == 0,
                    np.float16(np.nan),
                    source,
                ).astype("<f2"),
                hidden,
                tokens,
            ),
            "FAIL_REFERENCE_CAPTURE_V3_SOURCE_NUMERICS",
        ),
        (
            lambda source, hidden, tokens: (
                source,
                (hidden + np.float32(0.0001)).astype("<f4"),
                tokens,
            ),
            "FAIL_REFERENCE_CAPTURE_V3_MATERIALIZATION_IDENTITY",
        ),
        (
            lambda source, hidden, tokens: (
                np.concatenate((source[:1], source[:1], source[2:])),
                np.concatenate((hidden[:1], hidden[:1], hidden[2:])),
                tokens,
            ),
            "FAIL_REFERENCE_CAPTURE_V3_STRUCTURE_SANITY",
        ),
    ],
)
def test_gate_evaluator_preserves_frozen_failure_order(mutate, expected: str) -> None:
    source = _witness()
    hidden = source.astype("<f4")
    tokens = [[100 + index] for index in range(8)]
    changed_source, changed_hidden, changed_tokens = mutate(source, hidden, tokens)
    report = evaluate_reference_capture_v3_capture(
        tokens=changed_tokens,
        source_f16=changed_source,
        hidden_f32=changed_hidden,
        source_summaries=_summaries(changed_source),
    )
    assert report["valid"] is False
    assert report["outcome_status"] == expected


def test_operational_failure_preserves_exact_failure_package_without_error_text(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    output = write_reference_capture_v3_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "failure",
        authorized=True,
        asset_validator=_asset,
        capture_worker=_worker(_witness(), fail=RuntimeError("secret prompt-like detail")),
    )
    assert {item.name for item in output.iterdir() if item.is_file()} == FAILURE_FILES
    failure = load_json_object(output / "reference_capture_v3_failure.json")
    assert failure["outcome_status"] == "FAIL_REFERENCE_CAPTURE_V3_OPERATIONAL"
    assert failure["failure_stage"] == "reference_forward_and_source_materialization"
    assert failure["same_contract_retry_authorized"] is False
    assert "error" not in failure
    assert "secret prompt-like detail" not in (output / "reference_capture_v3_failure.json").read_text()
    assert validate_reference_capture_v3_package(output)["valid"] is True


def test_asset_failure_still_preserves_attempt_before_any_model_work(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    def failing_asset(_: Path) -> dict[str, object]:
        raise ValueError("asset binding failed")

    output = write_reference_capture_v3_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "asset-failure",
        authorized=True,
        asset_validator=failing_asset,
        capture_worker=lambda _a, _b: pytest.fail("worker must not run"),
    )
    assert {item.name for item in output.iterdir() if item.is_file()} == FAILURE_FILES
    attempt = load_json_object(output / "reference_capture_v3_attempt.json")
    failure = load_json_object(output / "reference_capture_v3_failure.json")
    assert attempt["one_shot_execution_authority_consumed"] is False
    assert attempt["synthetic_test_package"] is True
    assert failure["synthetic_test_package"] is True
    assert failure["failure_stage"] == "runtime_and_asset_validation"
    assert failure["model_load_count"] == 0
    assert failure["forward_pass_count"] == 0
    assert validate_reference_capture_v3_package(output)["valid"] is True


def test_gate_failure_publishes_no_partial_tensor_files(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    source = _witness()
    hidden = source.astype("<f4")
    hidden[1] = hidden[0]
    output = write_reference_capture_v3_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "gate-failure",
        authorized=True,
        asset_validator=_asset,
        capture_worker=_worker(source, hidden=hidden),
    )
    failure = load_json_object(output / "reference_capture_v3_failure.json")
    assert failure["outcome_status"] == "FAIL_REFERENCE_CAPTURE_V3_MATERIALIZATION_IDENTITY"
    assert {item.name for item in output.iterdir() if item.is_file()} == FAILURE_FILES
    assert validate_reference_capture_v3_package(output)["valid"] is True


def test_package_validator_rejects_tensor_tamper(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    (output / "source_hidden_states.f16le").write_bytes(b"tamper")
    report = validate_reference_capture_v3_package(output)
    assert report["valid"] is False
    assert "reference_capture_v3_file_sha256_mismatch:source_hidden_states.f16le" in report["errors"]


def test_package_validator_rejects_extra_file(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    (output / "unexpected.bin").write_bytes(b"x")
    report = validate_reference_capture_v3_package(output)
    assert report["valid"] is False
    assert "reference_capture_v3_manifest_exact_file_set_mismatch" in report["errors"]


def test_package_validator_returns_structured_error_for_nonobject_manifest(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    (output / "manifest.json").write_text("[]\n")
    report = validate_reference_capture_v3_package(output)
    assert report["valid"] is False
    assert report["live_one_shot_result"] is False
    assert "reference_capture_v3_manifest_json_object_invalid" in report["errors"]


@pytest.mark.parametrize(
    ("filename", "mutate", "expected_error"),
    [
        (
            "adapter_capture_manifest.json",
            lambda payload: payload.update(source_hidden_state_file=[]),
            "reference_capture_v3_adapter_source_hidden_state_file_invalid",
        ),
        (
            "adapter_capture_manifest.json",
            lambda payload: payload.update(token_rows=[None] * 8),
            "reference_capture_v3_token_row_coverage_mismatch",
        ),
        (
            "reference_capture_v3_receipt.json",
            lambda payload: payload.update(source_summaries={}),
            "reference_capture_v3_receipt_source_summaries_invalid",
        ),
    ],
)
def test_package_validator_returns_structured_errors_for_malformed_nested_shapes(
    tmp_path: Path,
    payload_free_runtime: None,
    filename: str,
    mutate,
    expected_error: str,
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    artifact_path = output / filename
    artifact = load_json_object(artifact_path)
    mutate(artifact)
    write_json_object(artifact_path, artifact)
    _refresh_manifest_row(output, filename)
    report = validate_reference_capture_v3_package(output)
    assert report["valid"] is False
    assert report["live_one_shot_result"] is False
    assert expected_error in report["errors"]


def test_package_validator_returns_structured_error_for_nonobject_artifact(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    attempt_path = output / "reference_capture_v3_attempt.json"
    attempt_path.write_text("[]\n")
    _refresh_manifest_row(output, attempt_path.name)
    report = validate_reference_capture_v3_package(output)
    assert report["valid"] is False
    assert "reference_capture_v3_attempt_json_object_invalid" in report["errors"]


def test_package_validator_rejects_manifest_path_traversal_without_dereference(
    tmp_path: Path, payload_free_runtime: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    manifest_path = output / "manifest.json"
    manifest = load_json_object(manifest_path)
    manifest["files"][0]["path"] = "../../outside-package.json"
    write_json_object(manifest_path, manifest)
    observed_paths: list[Path] = []
    original_sha256_file = runner._sha256_file

    def record_path(path: Path) -> str:
        observed_paths.append(path)
        return original_sha256_file(path)

    monkeypatch.setattr(runner, "_sha256_file", record_path)
    report = validate_reference_capture_v3_package(output)
    assert report["valid"] is False
    assert "reference_capture_v3_manifest_file_path_invalid" in report["errors"]
    assert all(path.parent == output for path in observed_paths)


def test_package_validator_rejects_symlinked_file_without_reading_target(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    tensor_path = output / "source_hidden_states.f16le"
    outside_target = tmp_path / "outside-source-hidden-states.f16le"
    tensor_path.replace(outside_target)
    tensor_path.symlink_to(outside_target)
    report = validate_reference_capture_v3_package(output)
    assert report["valid"] is False
    assert (
        "reference_capture_v3_package_symlink_forbidden:source_hidden_states.f16le"
        in report["errors"]
    )


def test_package_validator_rejects_symlinked_package_directory(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    linked_output = tmp_path / "linked-success"
    linked_output.symlink_to(output, target_is_directory=True)
    report = validate_reference_capture_v3_package(linked_output)
    assert report["valid"] is False
    assert report["errors"] == ["reference_capture_v3_package_path_symlink_forbidden"]


@pytest.mark.parametrize(
    ("field", "value", "expected_error"),
    [
        (
            "schema_version",
            "sno.invalid.v1",
            "reference_capture_v3_manifest_schema_version_mismatch",
        ),
        (
            "run_id",
            "different-run",
            "reference_capture_v3_manifest_run_id_mismatch",
        ),
        (
            "v3_contract_canonical_sha256",
            "0" * 64,
            "reference_capture_v3_manifest_contract_digest_mismatch",
        ),
        (
            "live_one_shot_result",
            True,
            "reference_capture_v3_manifest_provenance_mismatch:live_one_shot_result",
        ),
        (
            "status",
            {"malformed": True},
            "reference_capture_v3_manifest_status_invalid",
        ),
    ],
)
def test_package_validator_rejects_manifest_binding_and_provenance_drift(
    tmp_path: Path,
    payload_free_runtime: None,
    field: str,
    value: object,
    expected_error: str,
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    manifest_path = output / "manifest.json"
    manifest = load_json_object(manifest_path)
    manifest[field] = value
    write_json_object(manifest_path, manifest)
    report = validate_reference_capture_v3_package(output)
    assert report["valid"] is False
    assert report["live_one_shot_result"] is False
    assert expected_error in report["errors"]


def test_package_validator_rejects_downstream_authority_drift(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    receipt_path = output / "reference_capture_v3_receipt.json"
    receipt = load_json_object(receipt_path)
    receipt["stage_b_equivalence_authorized"] = True
    write_json_object(receipt_path, receipt)
    manifest_path = output / "manifest.json"
    manifest = load_json_object(manifest_path)
    for row in manifest["files"]:
        if row["path"] == receipt_path.name:
            row["sha256"] = runner._sha256_file(receipt_path)
            row["size_bytes"] = receipt_path.stat().st_size
    write_json_object(manifest_path, manifest)
    report = validate_reference_capture_v3_package(output)
    assert report["valid"] is False
    assert (
        "reference_capture_v3_receipt_authority_mismatch:stage_b_equivalence_authorized"
        in report["errors"]
    )


def test_package_validator_rejects_raw_prompt_field_drift(
    tmp_path: Path, payload_free_runtime: None
) -> None:
    output = _write_success(tmp_path, payload_free_runtime)
    adapter_path = output / "adapter_capture_manifest.json"
    adapter = load_json_object(adapter_path)
    adapter["prompt_text"] = "forbidden"
    write_json_object(adapter_path, adapter)
    manifest_path = output / "manifest.json"
    manifest = load_json_object(manifest_path)
    for row in manifest["files"]:
        if row["path"] == adapter_path.name:
            row["sha256"] = runner._sha256_file(adapter_path)
            row["size_bytes"] = adapter_path.stat().st_size
    write_json_object(manifest_path, manifest)
    report = validate_reference_capture_v3_package(output)
    assert report["valid"] is False
    assert "reference_capture_v3_raw_prompt_field_forbidden:adapter" in report["errors"]


def test_runner_validator_rejects_contract_authority_drift() -> None:
    contract = load_json_object(REPO_ROOT / CONTRACT_PATH)
    drifted = copy.deepcopy(contract)
    drifted["reference_capture_v3_execution_authorized"] = True
    report = validate_reference_capture_v3_runner(drifted)
    assert report["valid"] is False
    assert "reference_capture_v3_contract_mismatch" in report["errors"]


def test_synthetic_controls_cover_required_negative_corruptions() -> None:
    report = build_reference_capture_v3_runner_conformance()["synthetic_gate_report"]
    assert report["controls"]["positive_controls_pass"] is True
    assert report["controls"]["negative_controls_rejected"] is True
    assert set(report["controls"]["negative"]) == {
        "synthetic_source_nan_injection",
        "synthetic_prompt_row_clone",
        "synthetic_selected_layer_clone",
        "synthetic_source_float16_witness_bit_flip",
        "synthetic_capture_float32_round_trip_corruption",
    }


def test_control_sensitivity_failure_uses_frozen_final_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controls = runner._build_control_report()
    controls["negative_controls_rejected"] = False
    monkeypatch.setattr(runner, "_build_control_report", lambda: controls)
    source = _witness()
    report = evaluate_reference_capture_v3_capture(
        tokens=[[100 + index] for index in range(8)],
        source_f16=source,
        hidden_f32=source.astype("<f4"),
        source_summaries=_summaries(source),
    )
    assert report["valid"] is False
    assert report["outcome_status"] == "FAIL_REFERENCE_CAPTURE_V3_CONTROL_SENSITIVITY"


def test_validation_cli_is_payload_free(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "ng-validate-pythia70m-reference-capture-v3-runner",
            "--repo-root",
            str(REPO_ROOT),
        ],
    )
    validate_main()
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["model_cache_read"] is False
    assert report["model_library_imported"] is False
    assert report["mps_accessed"] is False
    assert report["forward_pass_performed"] is False
