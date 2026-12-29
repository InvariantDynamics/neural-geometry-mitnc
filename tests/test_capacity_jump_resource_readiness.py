from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.capacity_jump_load_calibration import (
    _write_package,
    build_synthetic_load_calibration_receipt,
)
from neural_geometry.capacity_jump_resource_readiness import (
    AMENDMENT_CANONICAL_SHA256,
    AMENDMENT_PATH,
    LOAD_CALIBRATION_FILENAME,
    LOAD_CALIBRATION_MANIFEST_FILENAME,
    MODEL_WEIGHT_CONTRACT,
    build_resource_readiness_amendment,
    main,
    select_model_weight_files,
    selected_model_weight_receipt,
    validate_load_calibration_package,
    validate_load_calibration_receipt,
    validate_resource_readiness_amendment,
)
from neural_geometry.capacity_jump_runner import _load_preflight_inputs


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_frozen_resource_amendment_matches_builder_and_digest() -> None:
    contract, preregistration, registry = _load_preflight_inputs(REPO_ROOT)
    observed = load_json_object(REPO_ROOT / AMENDMENT_PATH)
    expected = build_resource_readiness_amendment(
        analysis_contract=contract,
        preregistration=preregistration,
        model_registry=registry,
    )

    assert observed == expected
    assert canonical_json_sha256(observed) == AMENDMENT_CANONICAL_SHA256
    report = validate_resource_readiness_amendment(
        observed,
        analysis_contract=contract,
        preregistration=preregistration,
        model_registry=registry,
    )
    assert report["valid"] is True
    assert report["model_cache_read"] is False
    assert report["hardware_memory_read"] is False
    assert report["capacity_one_shot_authorized"] is False


def test_loader_selection_counts_one_serialization_and_deduplicates_index(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.safetensors").write_bytes(b"safe")
    (snapshot / "pytorch_model.bin").write_bytes(b"alternate-format")

    selected_format, paths = select_model_weight_files(snapshot)
    receipt = selected_model_weight_receipt(snapshot)
    assert selected_format == "safetensors_single_file"
    assert [path.name for path in paths] == ["model.safetensors"]
    assert receipt["selected_weight_bytes"] == 4

    (snapshot / "model.safetensors").unlink()
    (snapshot / "pytorch_model.bin").unlink()
    (snapshot / "pytorch_model-00001-of-00002.bin").write_bytes(b"a")
    (snapshot / "pytorch_model-00002-of-00002.bin").write_bytes(b"bb")
    (snapshot / "pytorch_model.bin.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "pytorch_model-00001-of-00002.bin",
                    "b": "pytorch_model-00001-of-00002.bin",
                    "c": "pytorch_model-00002-of-00002.bin",
                }
            }
        ),
        encoding="utf-8",
    )
    selected_format, paths = select_model_weight_files(snapshot)
    assert selected_format == "pytorch_bin_sharded_indexed"
    assert [path.name for path in paths] == [
        "pytorch_model-00001-of-00002.bin",
        "pytorch_model-00002-of-00002.bin",
    ]
    assert selected_model_weight_receipt(snapshot)["selected_weight_bytes"] == 3


def test_frozen_weight_contract_exposes_corrected_410m_and_12b_accounting() -> None:
    assert MODEL_WEIGHT_CONTRACT["pythia410m"]["selected_weight_bytes"] == 911373632
    assert MODEL_WEIGHT_CONTRACT["pythia410m"]["excluded_alternate_weight_files"]
    assert MODEL_WEIGHT_CONTRACT["pythia12b"]["selected_weight_bytes"] == 23843328595
    assert len(MODEL_WEIGHT_CONTRACT["pythia12b"]["selected_weight_files"]) == 3


def test_synthetic_calibration_receipt_and_exact_package_validate(
    tmp_path: Path,
) -> None:
    receipt = build_synthetic_load_calibration_receipt()
    assert validate_load_calibration_receipt(receipt)["valid"] is True
    package = _write_package(
        output_dir=tmp_path / "calibration",
        repo_root=REPO_ROOT,
        receipt=receipt,
    )
    report = validate_load_calibration_package(package, repo_root=REPO_ROOT)
    assert report["valid"] is True
    assert {path.name for path in package.iterdir()} == {
        LOAD_CALIBRATION_FILENAME,
        LOAD_CALIBRATION_MANIFEST_FILENAME,
    }


def test_calibration_validation_rejects_boundary_and_rehashed_tampering(
    tmp_path: Path,
) -> None:
    receipt = build_synthetic_load_calibration_receipt()
    receipt["model_inference_used"] = True
    assert validate_load_calibration_receipt(receipt)["valid"] is False

    package = _write_package(
        output_dir=tmp_path / "calibration",
        repo_root=REPO_ROOT,
        receipt=build_synthetic_load_calibration_receipt(),
    )
    tampered = load_json_object(package / LOAD_CALIBRATION_FILENAME)
    tampered["model_receipts"][0]["host_identity"]["torch_version"] = "tampered"
    tampered["model_receipts"][0]["load_calibration_passed"] = True
    from neural_geometry.artifact_io import write_json_object
    from neural_geometry.capacity_jump_load_calibration import _manifest_for_receipt

    write_json_object(package / LOAD_CALIBRATION_FILENAME, tampered)
    write_json_object(
        package / LOAD_CALIBRATION_MANIFEST_FILENAME,
        _manifest_for_receipt(package / LOAD_CALIBRATION_FILENAME),
    )
    report = validate_load_calibration_package(package, repo_root=REPO_ROOT)
    assert report["valid"] is False
    assert "load_calibration_host_identity_drift_between_models" in report["errors"]


def test_resource_amendment_cli_is_static_and_authority_free(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["model_cache_read"] is False
    assert report["hardware_memory_read"] is False
    assert report["capacity_one_shot_authorized"] is False
