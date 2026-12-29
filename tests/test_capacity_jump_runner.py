from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.capacity_jump_cell_universe_amendment import (
    AMENDMENT_CANONICAL_SHA256 as CELL_UNIVERSE_AMENDMENT_SHA256,
    AMENDMENT_ID as CELL_UNIVERSE_AMENDMENT_ID,
)
from neural_geometry.capacity_jump_asset_binding import (
    CONTRACT_CANONICAL_SHA256 as ASSET_BINDING_CONTRACT_SHA256,
    CONTRACT_ID as ASSET_BINDING_CONTRACT_ID,
    CONTRACT_PATH as ASSET_BINDING_CONTRACT_PATH,
)
from neural_geometry.capacity_jump_runner import (
    AUTHORIZATION_FLAG,
    EXPECTED_PACKAGE_FILES,
    GIB,
    MANIFEST_FILENAME,
    MODEL_FILENAMES,
    SUMMARY_FILENAME,
    _load_preflight_inputs,
    _manifest_for_directory,
    build_runner_preflight,
    build_synthetic_conformance,
    centered_cosine_distance_vector,
    execute_live_capacity_jump,
    parse_swap_used_bytes,
    parse_vm_stat_available_bytes,
    validate_main,
    validate_synthetic_conformance_package,
    write_live_capacity_jump_package,
    write_synthetic_conformance_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_conformance_exercises_all_cells_without_live_authority() -> None:
    result = build_synthetic_conformance(REPO_ROOT)

    assert result["all_checks_passed"] is True
    assert result["checks"] == {
        "exact_cell_count": True,
        "exact_model_cell_counts": True,
        "12b_rank_margin_exceeds_410m": True,
        "12b_shape_margin_exceeds_410m": True,
        "aggregate_contains_no_prohibited_payload_fields": True,
    }
    assert result["model_aggregates"]["pythia410m"]["cell_count"] == 10
    assert result["model_aggregates"]["pythia12b"]["cell_count"] == 10
    assert result["cell_universe_amendment_id"] == CELL_UNIVERSE_AMENDMENT_ID
    assert result["cell_universe_amendment_sha256"] == CELL_UNIVERSE_AMENDMENT_SHA256
    assert result["asset_binding_contract_id"] == ASSET_BINDING_CONTRACT_ID
    assert result["asset_binding_contract_sha256"] == ASSET_BINDING_CONTRACT_SHA256
    assert result["model_aggregates"]["pythia410m"]["candidate_count"] == 0
    assert result["model_aggregates"]["pythia12b"]["candidate_count"] == 10
    assert result["comparison"]["outcome"] == "CAPACITY_CONDITIONED_SIGNAL"
    assert result["comparison"]["opportunity_surface_separately_identifiable"] is False
    assert result["synthetic_only"] is True
    assert result["model_cache_or_weights_accessed"] is False
    assert result["hardware_memory_accessed"] is False
    assert result["model_loaded"] is False
    assert result["model_inference_used"] is False
    assert result["stage2g_support_read"] is False
    assert result["scientific_gate_evaluated"] is False
    assert result["scientific_claim_ready"] is False


def test_runner_preflight_is_valid_and_authority_free() -> None:
    contract, preregistration, registry = _load_preflight_inputs(REPO_ROOT)
    report = build_runner_preflight(
        repo_root=REPO_ROOT,
        contract=contract,
        preregistration=preregistration,
        model_registry=registry,
    )

    assert report["valid"] is True
    assert report["runner_implementation_complete"] is True
    assert report["cell_universe_amendment_valid"] is True
    assert report["cell_universe_amendment_id"] == CELL_UNIVERSE_AMENDMENT_ID
    assert report["cell_universe_amendment_sha256"] == CELL_UNIVERSE_AMENDMENT_SHA256
    assert report["asset_binding_contract_valid"] is True
    assert report["asset_binding_contract_id"] == ASSET_BINDING_CONTRACT_ID
    assert report["asset_binding_contract_sha256"] == ASSET_BINDING_CONTRACT_SHA256
    assert report["synthetic_cell_count"] == 20
    assert report["required_authorization_flag"] == AUTHORIZATION_FLAG
    assert report["model_cache_read"] is False
    assert report["hardware_memory_read"] is False
    assert report["model_loaded"] is False
    assert report["model_inference_used"] is False
    assert report["payload_generated"] is False
    assert report["capacity_one_shot_authorized"] is False
    assert report["stage2g_role_reopened"] is False
    assert report["scientific_claim_ready"] is False
    assert report["real_snapshot_asset_attestation_bound"] is False
    assert report["live_execution_ready"] is False
    assert report["next_step"] == (
        "separate_authority_bearing_real_snapshot_asset_attestation"
    )


def test_runner_preflight_rejects_cell_universe_amendment_drift() -> None:
    contract, preregistration, registry = _load_preflight_inputs(REPO_ROOT)
    amendment = load_json_object(
        REPO_ROOT
        / "protocols/measurement_contracts/neural_geometry_capacity_jump_cell_universe_amendment_v1.json"
    )
    drifted = deepcopy(amendment)
    drifted["cell_universe_contract"]["inferential_cells_per_model"] = 20

    report = build_runner_preflight(
        repo_root=REPO_ROOT,
        contract=contract,
        preregistration=preregistration,
        model_registry=registry,
        cell_universe_amendment=drifted,
    )

    assert report["valid"] is False
    assert report["runner_implementation_complete"] is False
    assert any(
        error.startswith("cell_universe_amendment:") for error in report["errors"]
    )


def test_runner_preflight_rejects_asset_binding_contract_drift() -> None:
    contract, preregistration, registry = _load_preflight_inputs(REPO_ROOT)
    asset_contract = load_json_object(REPO_ROOT / ASSET_BINDING_CONTRACT_PATH)
    drifted = deepcopy(asset_contract)
    drifted["execution_boundary"]["real_model_cache_read_authorized"] = True

    report = build_runner_preflight(
        repo_root=REPO_ROOT,
        contract=contract,
        preregistration=preregistration,
        model_registry=registry,
        asset_binding_contract=drifted,
    )

    assert report["valid"] is False
    assert report["runner_implementation_complete"] is False
    assert report["asset_binding_contract_valid"] is False
    assert any(
        error.startswith("asset_binding_contract:") for error in report["errors"]
    )


def test_missing_authorization_stops_before_output_cache_or_hardware_access(
    tmp_path: Path,
) -> None:
    calls = 0

    def forbidden_memory_probe() -> dict[str, int]:
        nonlocal calls
        calls += 1
        raise AssertionError("hardware memory must not be read before authorization")

    output = tmp_path / "live"
    cache = tmp_path / "cache-that-must-not-be-read"
    with pytest.raises(PermissionError, match="explicit one-shot authorization"):
        execute_live_capacity_jump(
            repo_root=REPO_ROOT,
            output_dir=output,
            hf_hub_cache=cache,
            load_calibration_package_dir=tmp_path / "calibration-that-must-not-be-read",
            device="mps",
            authorize_capacity_jump_one_shot=False,
            memory_probe=forbidden_memory_probe,
        )

    assert calls == 0
    assert output.exists() is False
    assert cache.exists() is False


def test_authorized_live_execution_remains_blocked_before_access_or_output(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def forbidden_probe() -> dict[str, int]:
        calls.append("probe")
        raise AssertionError("asset gate must stop before any probe")

    output = tmp_path / "live"
    cache = tmp_path / "cache-that-must-not-be-read"
    calibration = tmp_path / "calibration-that-must-not-be-read"
    with pytest.raises(PermissionError, match="real-snapshot asset attestation"):
        write_live_capacity_jump_package(
            repo_root=REPO_ROOT,
            output_dir=output,
            hf_hub_cache=cache,
            load_calibration_package_dir=calibration,
            device="mps",
            authorize_capacity_jump_one_shot=True,
            memory_probe=forbidden_probe,
            host_probe=forbidden_probe,
        )

    assert calls == []
    assert output.exists() is False
    assert cache.exists() is False
    assert calibration.exists() is False


def test_centered_cosine_rejects_degenerate_and_nonfinite_vectors() -> None:
    with pytest.raises(ValueError, match="positive finite norms"):
        centered_cosine_distance_vector([[1.0, 1.0]] * 4)
    with pytest.raises(ValueError, match="finite"):
        centered_cosine_distance_vector(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [float("nan"), -1.0]]
        )


def test_memory_parsers_are_exact() -> None:
    vm_stat = """Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 100.\nPages active: 999.\nPages inactive: 200.\nPages speculative: 25.\n"""
    swap = "total = 4096.00M  used = 1.50G  free = 2558.50M"
    assert parse_vm_stat_available_bytes(vm_stat) == 325 * 16384
    assert parse_swap_used_bytes(swap) == int(1.5 * GIB)


def test_synthetic_package_is_exact_atomic_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    package = write_synthetic_conformance_package(
        repo_root=REPO_ROOT, output_dir=tmp_path / "package"
    )
    validation = validate_synthetic_conformance_package(
        package_dir=package, repo_root=REPO_ROOT
    )

    assert validation["valid"] is True
    assert {path.name for path in package.iterdir()} == EXPECTED_PACKAGE_FILES
    assert load_json_object(package / SUMMARY_FILENAME)["all_checks_passed"] is True
    assert load_json_object(package / MODEL_FILENAMES["pythia410m"])[
        "model_key_is_synthetic_namespace_only"
    ] is True
    with pytest.raises(FileExistsError, match="refuse to overwrite"):
        write_synthetic_conformance_package(repo_root=REPO_ROOT, output_dir=package)


def test_synthetic_validator_rejects_rehashed_result_tampering(tmp_path: Path) -> None:
    package = write_synthetic_conformance_package(
        repo_root=REPO_ROOT, output_dir=tmp_path / "package"
    )
    summary_path = package / SUMMARY_FILENAME
    summary = load_json_object(summary_path)
    summary["comparison"]["outcome"] = "NO_12B_IMPROVEMENT"
    write_json_object(summary_path, summary)
    manifest = load_json_object(package / MANIFEST_FILENAME)
    package_id = manifest["package_id"]
    write_json_object(
        package / MANIFEST_FILENAME,
        _manifest_for_directory(package, synthetic_only=True, package_id=package_id),
    )

    validation = validate_synthetic_conformance_package(
        package_dir=package, repo_root=REPO_ROOT
    )
    assert validation["valid"] is False
    assert f"deterministic_replay_mismatch:{SUMMARY_FILENAME}" in validation["errors"]


def test_synthetic_validator_rejects_symlink_before_content_trust(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"not": "a manifest"}), encoding="utf-8")
    package = tmp_path / "package"
    package.mkdir()
    (package / MANIFEST_FILENAME).symlink_to(outside)

    validation = validate_synthetic_conformance_package(
        package_dir=package, repo_root=REPO_ROOT
    )
    assert validation["valid"] is False
    assert "package_contains_symlink" in validation["errors"]


def test_validation_cli_is_synthetic_only_and_does_not_grant_authority(
    capsys: pytest.CaptureFixture[str],
) -> None:
    validate_main(["--repo-root", str(REPO_ROOT)])
    report = json.loads(capsys.readouterr().out)

    assert report["valid"] is True
    assert report["model_cache_read"] is False
    assert report["hardware_memory_read"] is False
    assert report["model_loaded"] is False
    assert report["model_inference_used"] is False
    assert report["capacity_one_shot_authorized"] is False
    assert report["stage2g_role_reopened"] is False
    assert report["scientific_claim_ready"] is False
