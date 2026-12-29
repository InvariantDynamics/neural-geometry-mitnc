from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

import neural_geometry.reference_capture_v2_runner as runner
from neural_geometry.artifact_io import load_json_object
from neural_geometry.reference_capture_remediation import (
    CONTRACT_PATH as REMEDIATION_CONTRACT_PATH,
)
from neural_geometry.reference_capture_v2_runner import (
    AUTHORITY_FIELDS,
    CONTRACT_PATH,
    MODEL_ID,
    MODEL_REVISION,
    SOURCE_WEIGHT_SHA256,
    build_reference_capture_v2_runner_contract,
    validate_main,
    validate_reference_capture_v2_package,
    validate_reference_capture_v2_runner,
    write_reference_capture_v2_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _capture() -> np.ndarray:
    prompt = np.arange(8, dtype=np.float32)[:, None, None]
    layer = np.arange(3, dtype=np.float32)[None, :, None]
    hidden = np.arange(512, dtype=np.float32)[None, None, :]
    return (
        np.sin((prompt + 1) * (hidden + 1) * 0.017)
        + np.cos((layer + 1) * (hidden + 1) * 0.011)
        + prompt * 0.03
        + layer * 0.2
    ).astype("<f4")


def _asset(_: Path) -> dict[str, object]:
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_weight_sha256": SOURCE_WEIGHT_SHA256,
        "required_files_present": True,
    }


def _worker(hidden: np.ndarray):
    def work(_: Path, progress: dict[str, object]) -> dict[str, object]:
        progress["tokenizer_loaded"] = True
        progress["model_loaded"] = True
        progress["forward_pass_count"] = 8
        return {
            "tokens": [[100 + index, 200 + index] for index in range(8)],
            "hidden": hidden,
            "elapsed_seconds": 0.25,
        }

    return work


def test_frozen_runner_contract_matches_builder_and_validates() -> None:
    contract = load_json_object(REPO_ROOT / CONTRACT_PATH)
    remediation = load_json_object(REPO_ROOT / REMEDIATION_CONTRACT_PATH)
    assert contract == build_reference_capture_v2_runner_contract()
    report = validate_reference_capture_v2_runner(
        contract, remediation_contract=remediation
    )
    assert report["valid"] is True
    assert report["synthetic_conformance"]["valid"] is True
    assert all(contract[field] is False for field in AUTHORITY_FIELDS)


def test_missing_authorization_stops_before_paths_assets_or_worker(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def forbidden_asset(_: Path) -> dict[str, object]:
        calls.append("asset")
        raise AssertionError("asset validator must not run")

    def forbidden_worker(_: Path, __: dict[str, object]) -> dict[str, object]:
        calls.append("worker")
        raise AssertionError("capture worker must not run")

    with pytest.raises(PermissionError, match="separate one-shot authority"):
        write_reference_capture_v2_package(
            repo_root=REPO_ROOT,
            model_snapshot=tmp_path / "missing-model",
            output_dir=tmp_path / "output",
            authorized=False,
            asset_validator=forbidden_asset,
            capture_worker=forbidden_worker,
        )
    assert calls == []
    assert not (tmp_path / "output").exists()


def test_injected_healthy_capture_writes_atomic_success_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "_validate_runtime_versions", lambda: dict(runner.RUNTIME_VERSIONS))
    output = write_reference_capture_v2_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "success",
        authorized=True,
        asset_validator=_asset,
        capture_worker=_worker(_capture()),
    )
    manifest = load_json_object(output / "manifest.json")
    receipt = load_json_object(output / "reference_capture_v2_receipt.json")
    adapter = load_json_object(output / "adapter_capture_manifest.json")
    assert manifest["status"] == "PASS_REFERENCE_CAPTURE_V2_SANITY"
    assert manifest["capture_sanity"]["valid"] is True
    assert receipt["forward_pass_count"] == 8
    assert receipt["stage_b_equivalence_authorized"] is False
    assert adapter["runtime"]["materialization"] == (
        "staged_cpu_then_float32_owned_numpy_copy"
    )
    assert {row["path"] for row in manifest["files"]} == {
        "adapter_capture_manifest.json",
        "hidden_states.f32le",
        "reference_capture_v2_receipt.json",
        "token_ids.i32le",
    }
    assert validate_reference_capture_v2_package(output)["valid"] is True


def test_corrupt_capture_is_preserved_as_failure_and_not_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "_validate_runtime_versions", lambda: dict(runner.RUNTIME_VERSIONS))
    corrupt = _capture()
    corrupt[1:] = corrupt[0]
    output = write_reference_capture_v2_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "failure",
        authorized=True,
        asset_validator=_asset,
        capture_worker=_worker(corrupt),
    )
    manifest = load_json_object(output / "manifest.json")
    failure = load_json_object(output / "reference_capture_v2_failure.json")
    assert manifest["status"] == "FAIL_REFERENCE_CAPTURE_V2_OPERATIONAL"
    assert failure["failure_stage"] == "reference_forward_and_materialization"
    assert failure["forward_pass_count"] == 8
    assert failure["same_contract_retry_authorized"] is False
    assert not (output / "reference_capture_v2_receipt.json").exists()
    assert validate_reference_capture_v2_package(output)["valid"] is True


def test_package_validator_rejects_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "_validate_runtime_versions", lambda: dict(runner.RUNTIME_VERSIONS))
    output = write_reference_capture_v2_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "tamper",
        authorized=True,
        asset_validator=_asset,
        capture_worker=_worker(_capture()),
    )
    (output / "hidden_states.f32le").write_bytes(b"tamper")
    report = validate_reference_capture_v2_package(output)
    assert report["valid"] is False
    assert "reference_capture_v2_file_sha256_mismatch:hidden_states.f32le" in report["errors"]


def test_validator_rejects_authority_or_contract_drift() -> None:
    contract = build_reference_capture_v2_runner_contract()
    remediation = load_json_object(REPO_ROOT / REMEDIATION_CONTRACT_PATH)
    authorized = copy.deepcopy(contract)
    authorized["reference_capture_v2_execution_authorized"] = True
    assert validate_reference_capture_v2_runner(
        authorized, remediation_contract=remediation
    )["valid"] is False


def test_validation_cli_is_payload_free(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["ng-validate-pythia70m-reference-capture-v2", "--repo-root", str(REPO_ROOT)],
    )
    validate_main()
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["model_cache_read"] is False
    assert report["model_or_tokenizer_loaded"] is False
    assert report["mps_accessed"] is False
    assert report["forward_pass_performed"] is False
