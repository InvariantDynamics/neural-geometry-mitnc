from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from neural_geometry.system_resonance_g4_conformance import (
    EXPECTED_ROLES,
    PACKAGE_PATHS,
    adversarial_self_tests,
    build_cost_ledger,
    build_package,
    canonical_json_sha256,
    generate_synthetic_fixture,
    load_json,
    package_symlinks,
    run_synthetic_conformance,
    sha256_file,
    validate_contract,
    validate_package,
)

ROOT = Path(__file__).resolve().parents[1]
CONSUMER_ROOT = ROOT.parent / "systems-resonance"
CONTRACT_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g4-runner-conformance.v0.1.json"
)


def contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def test_contract_authorizes_only_synthetic_conformance() -> None:
    validation = validate_contract(
        contract(),
        contract_path=CONTRACT_PATH,
        consumer_repo_root=CONSUMER_ROOT,
    )

    assert validation["valid"] is True
    assert validation["g4_execution_authorized"] is False
    assert set(validation["protocol_bindings"]) == {"base_trial", "cost_policy"}


def test_contract_hash_drift_requires_a_new_version(tmp_path: Path) -> None:
    changed_path = tmp_path / "contract.json"
    changed_path.write_text(CONTRACT_PATH.read_text(encoding="utf-8") + "\n")

    with pytest.raises(ValueError, match="contract hash drifted"):
        validate_contract(
            contract(),
            contract_path=changed_path,
            consumer_repo_root=CONSUMER_ROOT,
        )


@pytest.mark.parametrize(
    "flag",
    [
        "model_load_authorized",
        "model_cache_or_weight_access_authorized",
        "neural_geometry_lab_access_authorized",
        "g4_record_generation_authorized",
        "g4_shortcut_training_authorized",
        "primary_evaluation_authorized",
        "replication_authorized",
    ],
)
def test_contract_rejects_any_g4_or_model_authorization(flag: str) -> None:
    changed = copy.deepcopy(contract())
    changed["conformance_boundary"][flag] = True

    with pytest.raises(ValueError, match="cannot authorize G4 or model execution"):
        validate_contract(
            changed,
            contract_path=CONTRACT_PATH,
            consumer_repo_root=CONSUMER_ROOT,
        )


def test_fixture_and_affine_recovery_are_deterministic_and_bounded() -> None:
    frozen = contract()
    first = generate_synthetic_fixture(frozen)
    second = generate_synthetic_fixture(frozen)
    result = run_synthetic_conformance(first, frozen)

    assert canonical_json_sha256(first) == canonical_json_sha256(second)
    assert len(first["rows"]) == sum(EXPECTED_ROLES.values()) == 30
    assert all(
        row["group_id"].startswith("g4_runner_conformance_synthetic__")
        for row in first["rows"]
    )
    assert result["synthetic_gate"]["predictive_path_expectation_passed"] is True
    assert result["synthetic_gate"]["g4_scientific_gate_evaluated"] is False
    assert result["selection_audit"]["evaluation_used_for_selection"] is False
    assert result["selection_audit"]["post_selection_refit_performed"] is False
    assert set(result["controls"]) == {
        "training_mean",
        "layer12_persistence",
        "target_permutation",
        "flat_feature_ablation",
    }


def test_runner_rejects_nonfinite_dimensions_and_wrong_counts() -> None:
    frozen = contract()
    fixture = generate_synthetic_fixture(frozen)
    outcomes = adversarial_self_tests(fixture, frozen)

    assert [row["test_id"] for row in outcomes] == frozen["synthetic_fixture_contract"][
        "required_adversarial_self_tests"
    ]
    assert all(row["status"] == "pass" for row in outcomes)


def test_valid_negative_fixture_retains_continuous_errors_and_controls() -> None:
    frozen = contract()
    fixture = generate_synthetic_fixture(frozen)
    for row in fixture["rows"]:
        target = np.sin(np.asarray(row["flat_feature_vector"], dtype=float) * 3.0)
        row["target_vector"] = target.tolist()
        row["direct_replay_vector"] = target.tolist()

    result = run_synthetic_conformance(fixture, frozen)

    assert result["synthetic_gate"]["outcome"] == "synthetic_no_affine_recovery"
    assert result["synthetic_gate"]["predictive_path_expectation_passed"] is False
    assert len(result["candidate"]["evaluation"]["group_rmse"]) == 6
    assert len(result["candidate"]["evaluation"]["component_absolute_errors"]) == 6
    assert set(result["controls"]) == {
        "training_mean",
        "layer12_persistence",
        "target_permutation",
        "flat_feature_ablation",
    }


def test_cost_emission_preserves_both_unresolved_nonclaim_profiles() -> None:
    ledger = build_cost_ledger(contract())

    assert ledger["both_profiles_reported"] is True
    assert ledger["profiles_blended"] is False
    assert ledger["source_acquisition_cost_unresolved"] is True
    assert ledger["synthetic_costs_claim_bearing"] is False
    assert [row["profile_id"] for row in ledger["resource_profiles"]] == [
        "cold_start_fully_burdened_recurring_60",
        "independent_upstream_byproduct_incremental_6",
    ]
    assert ledger["resource_profiles"][1]["eligibility_status"] == (
        "unavailable_not_adjudicated"
    )
    assert all(row["shortcut_gain"] is None for row in ledger["resource_profiles"])
    assert ledger["component_rows"][0]["flop_estimate_each"] == pytest.approx(
        1633.3333333333333
    )


def test_package_build_and_producer_validation_are_atomic(tmp_path: Path) -> None:
    output = tmp_path / "package"
    build_package(
        argparse.Namespace(
            repo_root=ROOT,
            consumer_repo_root=CONSUMER_ROOT,
            contract=CONTRACT_PATH,
            output_dir=output,
        )
    )

    validation = validate_package(
        package_dir=output,
        contract=contract(),
        contract_path=CONTRACT_PATH,
        consumer_repo_root=CONSUMER_ROOT,
    )
    assert validation["valid"] is True
    assert validation["required_checks_passed"] == 13
    assert validation["g4_execution_authorized"] is False
    assert {
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file()
    } == (set(PACKAGE_PATHS.values()) | {"package_manifest.json"})

    with pytest.raises(FileExistsError, match="refuse to overwrite"):
        build_package(
            argparse.Namespace(
                repo_root=ROOT,
                consumer_repo_root=CONSUMER_ROOT,
                contract=CONTRACT_PATH,
                output_dir=output,
            )
        )


def test_package_validation_rejects_rehashed_result_tampering(tmp_path: Path) -> None:
    output = tmp_path / "package"
    build_package(
        argparse.Namespace(
            repo_root=ROOT,
            consumer_repo_root=CONSUMER_ROOT,
            contract=CONTRACT_PATH,
            output_dir=output,
        )
    )
    result_path = output / PACKAGE_PATHS["runner_result"]
    result = load_json(result_path)
    result["candidate"]["evaluation"]["macro_error"] += 0.25
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_path = output / "package_manifest.json"
    manifest = load_json(manifest_path)
    manifest["artifacts"]["runner_result"]["sha256"] = sha256_file(result_path)
    manifest["artifacts"]["runner_result"]["size_bytes"] = result_path.stat().st_size
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="deterministic replay"):
        validate_package(
            package_dir=output,
            contract=contract(),
            contract_path=CONTRACT_PATH,
            consumer_repo_root=CONSUMER_ROOT,
        )


def test_symlink_scan_precedes_content_read(tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text('{"not": "a package"}\n', encoding="utf-8")
    package = tmp_path / "package"
    package.mkdir()
    (package / "package_manifest.json").symlink_to(outside)

    assert package_symlinks(package) == ["package_manifest.json"]
    with pytest.raises(ValueError, match="contains symlinks"):
        validate_package(
            package_dir=package,
            contract=contract(),
            contract_path=CONTRACT_PATH,
            consumer_repo_root=CONSUMER_ROOT,
        )
