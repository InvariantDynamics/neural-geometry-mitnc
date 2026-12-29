from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import neural_geometry.reference_capture_finiteness_canary as canary
from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.reference_capture_finiteness_canary import (
    ARMS,
    AUTHORITY_FIELDS,
    CONTRACT_PATH,
    FAILURE_REVIEW_CONTRACT_PATH,
    MODEL_ID,
    MODEL_REVISION,
    SOURCE_WEIGHT_SHA256,
    _synthetic_arm,
    adjudicate_canary,
    build_finiteness_canary_runner_contract,
    validate_finiteness_canary_package,
    validate_finiteness_canary_runner,
    validate_main,
    write_finiteness_canary_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _asset(_: Path) -> dict[str, object]:
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_weight_sha256": SOURCE_WEIGHT_SHA256,
    }


def _worker(pattern: tuple[bool, bool, bool], *, error_arm: int | None = None):
    def work(_: Path, progress: dict[str, object]) -> dict[str, object]:
        progress["tokenizer_loaded"] = True
        progress["model_load_count"] = 3
        progress["forward_pass_count"] = 3 if error_arm is None else 2
        rows = [
            _synthetic_arm(arm["arm_id"], finite=finite)
            for arm, finite in zip(ARMS, pattern, strict=True)
        ]
        if error_arm is not None:
            rows[error_arm] = {
                "arm_id": ARMS[error_arm]["arm_id"],
                "configuration": dict(ARMS[error_arm]),
                "status": "ERROR",
                "model_loaded": True,
                "forward_pass_performed": False,
                "error_type": "RuntimeError",
                "error": "synthetic arm failure",
                "elapsed_seconds": 0.01,
            }
        return {
            "public_sentinel_id": canary.PUBLIC_SENTINEL["sentinel_id"],
            "token_count": 3,
            "token_ids_canonical_sha256": canonical_json_sha256([1, 2, 3]),
            "arm_results": rows,
        }

    return work


def test_frozen_canary_contract_matches_builder_and_validates() -> None:
    contract = load_json_object(REPO_ROOT / CONTRACT_PATH)
    failure_review = load_json_object(REPO_ROOT / FAILURE_REVIEW_CONTRACT_PATH)

    assert contract == build_finiteness_canary_runner_contract()
    report = validate_finiteness_canary_runner(
        contract, failure_review_contract=failure_review
    )

    assert report["valid"] is True
    assert report["synthetic_conformance"]["valid"] is True
    assert report["model_cache_read"] is False
    assert report["forward_pass_performed"] is False
    assert all(contract[field] is False for field in AUTHORITY_FIELDS)


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ((True, True, False), "CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED"),
        ((True, False, False), "CANARY_MPS_FLOAT16_SHARED_NONFINITE"),
        ((True, False, True), "CANARY_SDPA_SPECIFIC_OR_ORDERING_ANOMALY"),
        ((True, True, True), "CANARY_ALL_ARMS_FINITE_FULL_RUN_INTERACTION_UNRESOLVED"),
        ((False, True, False), "CANARY_CPU_CONTROL_INVALID"),
    ],
)
def test_adjudication_table_is_frozen(
    pattern: tuple[bool, bool, bool], expected: str
) -> None:
    rows = [
        _synthetic_arm(arm["arm_id"], finite=finite)
        for arm, finite in zip(ARMS, pattern, strict=True)
    ]
    assert adjudicate_canary(rows) == expected


def test_missing_authorization_stops_before_paths_assets_or_worker(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def forbidden_asset(_: Path) -> dict[str, object]:
        calls.append("asset")
        raise AssertionError("asset validator must not run")

    def forbidden_worker(_: Path, __: dict[str, object]) -> dict[str, object]:
        calls.append("worker")
        raise AssertionError("canary worker must not run")

    with pytest.raises(PermissionError, match="separate one-shot authority"):
        write_finiteness_canary_package(
            repo_root=REPO_ROOT,
            model_snapshot=tmp_path / "missing-model",
            output_dir=tmp_path / "output",
            authorized=False,
            asset_validator=forbidden_asset,
            canary_worker=forbidden_worker,
        )
    assert calls == []
    assert not (tmp_path / "output").exists()


def test_injected_discriminating_result_writes_metadata_only_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(canary, "_validate_runtime_versions", lambda: dict(canary.RUNTIME_VERSIONS))
    output = write_finiteness_canary_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "canary",
        authorized=True,
        asset_validator=_asset,
        canary_worker=_worker((True, True, False)),
    )
    receipt = load_json_object(output / "finiteness_canary_receipt.json")
    manifest = load_json_object(output / "manifest.json")

    assert receipt["outcome_status"] == "CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED"
    assert receipt["forward_pass_count"] == 3
    assert receipt["raw_prompt_text_persisted"] is False
    assert receipt["token_ids_persisted"] is False
    assert receipt["raw_payloads_persisted"] is False
    assert receipt["reference_recapture_authorized"] is False
    assert manifest["metadata_only"] is True
    assert {item.name for item in output.iterdir()} == {
        "finiteness_canary_receipt.json",
        "manifest.json",
    }
    assert validate_finiteness_canary_package(output)["valid"] is True


def test_distinct_arm_failure_is_preserved_without_retry_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(canary, "_validate_runtime_versions", lambda: dict(canary.RUNTIME_VERSIONS))
    output = write_finiteness_canary_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "arm-failure",
        authorized=True,
        asset_validator=_asset,
        canary_worker=_worker((True, True, True), error_arm=1),
    )
    receipt = load_json_object(output / "finiteness_canary_receipt.json")

    assert receipt["outcome_status"] == "FAIL_CANARY_OPERATIONAL"
    assert receipt["automatic_retry_authorized"] is False
    assert receipt["same_contract_retry_authorized"] is False
    assert receipt["arm_results"][1]["status"] == "ERROR"
    assert validate_finiteness_canary_package(output)["valid"] is True


def test_package_validator_rejects_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(canary, "_validate_runtime_versions", lambda: dict(canary.RUNTIME_VERSIONS))
    output = write_finiteness_canary_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "tamper",
        authorized=True,
        asset_validator=_asset,
        canary_worker=_worker((True, True, True)),
    )
    with (output / "finiteness_canary_receipt.json").open("a", encoding="utf-8") as stream:
        stream.write(" ")
    report = validate_finiteness_canary_package(output)
    assert report["valid"] is False
    assert "finiteness_canary_receipt_sha256_mismatch" in report["errors"]


def test_package_validator_rejects_raw_payload_even_with_regenerated_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(canary, "_validate_runtime_versions", lambda: dict(canary.RUNTIME_VERSIONS))
    output = write_finiteness_canary_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "raw-payload",
        authorized=True,
        asset_validator=_asset,
        canary_worker=_worker((True, True, True)),
    )
    receipt_path = output / "finiteness_canary_receipt.json"
    receipt = load_json_object(receipt_path)
    receipt["token_ids"] = [1, 2, 3]
    canary.write_json_object(receipt_path, receipt)
    canary._write_manifest(output)

    report = validate_finiteness_canary_package(output)
    assert report["valid"] is False
    assert "finiteness_canary_forbidden_raw_payload_key" in report["errors"]


def test_package_validator_rejects_inconsistent_finiteness_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(canary, "_validate_runtime_versions", lambda: dict(canary.RUNTIME_VERSIONS))
    output = write_finiteness_canary_package(
        repo_root=REPO_ROOT,
        model_snapshot=tmp_path / MODEL_REVISION,
        output_dir=tmp_path / "bad-counts",
        authorized=True,
        asset_validator=_asset,
        canary_worker=_worker((True, True, True)),
    )
    receipt_path = output / "finiteness_canary_receipt.json"
    receipt = load_json_object(receipt_path)
    receipt["arm_results"][0]["hidden_state_summaries"][0]["finite_count"] = 511
    canary.write_json_object(receipt_path, receipt)
    canary._write_manifest(output)

    report = validate_finiteness_canary_package(output)
    assert report["valid"] is False
    assert "finiteness_canary_arm_0_finite_partition_invalid" in report["errors"]


def test_validator_rejects_authority_or_contract_drift() -> None:
    contract = build_finiteness_canary_runner_contract()
    failure_review = load_json_object(REPO_ROOT / FAILURE_REVIEW_CONTRACT_PATH)

    authorized = copy.deepcopy(contract)
    authorized["canary_execution_authorized"] = True
    assert validate_finiteness_canary_runner(
        authorized, failure_review_contract=failure_review
    )["valid"] is False

    mutated = copy.deepcopy(contract)
    mutated["runner"]["maximum_forward_pass_count"] = 4
    assert validate_finiteness_canary_runner(
        mutated, failure_review_contract=failure_review
    )["valid"] is False


def test_validation_cli_is_payload_free(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["ng-validate-pythia70m-finiteness-canary", "--repo-root", str(REPO_ROOT)],
    )
    validate_main()
    report = json.loads(capsys.readouterr().out)

    assert report["valid"] is True
    assert report["canary_execution_authorized"] is False
    assert report["model_cache_read"] is False
    assert report["model_or_tokenizer_loaded"] is False
    assert report["mps_accessed"] is False
    assert report["forward_pass_performed"] is False
