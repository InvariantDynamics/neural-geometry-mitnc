from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

import neural_geometry.capacity_jump_asset_binding as asset_binding
from neural_geometry.artifact_io import (
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.capacity_jump_asset_binding import (
    ANALYSIS_CONTRACT_PATH,
    ATTESTATION_FILENAME,
    CELL_AMENDMENT_PATH,
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_PATH,
    MANIFEST_FILENAME,
    MODEL_ASSET_ROSTERS,
    PREREGISTRATION_PATH,
    RESOURCE_AMENDMENT_PATH,
    SYNTHETIC_FIXTURE_MARKER,
    SYNTHETIC_FIXTURE_MARKER_FILENAME,
    build_capacity_jump_asset_binding_contract,
    main,
    validate_capacity_jump_asset_binding_contract,
    validate_synthetic_asset_attestation_package,
    write_synthetic_asset_attestation_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, dict, dict, dict]:
    return (
        load_json_object(REPO_ROOT / CONTRACT_PATH),
        load_json_object(REPO_ROOT / PREREGISTRATION_PATH),
        load_json_object(REPO_ROOT / ANALYSIS_CONTRACT_PATH),
        load_json_object(REPO_ROOT / RESOURCE_AMENDMENT_PATH),
        load_json_object(REPO_ROOT / CELL_AMENDMENT_PATH),
    )


def _validate(payload: dict) -> dict:
    _, preregistration, analysis, resource, cell = _inputs()
    return validate_capacity_jump_asset_binding_contract(
        payload,
        preregistration=preregistration,
        analysis_contract=analysis,
        resource_amendment=resource,
        cell_amendment=cell,
    )


def _write_fake_fixture(root: Path) -> Path:
    root.mkdir()
    (root / SYNTHETIC_FIXTURE_MARKER_FILENAME).write_text(
        SYNTHETIC_FIXTURE_MARKER, encoding="utf-8"
    )
    for model_key, model in MODEL_ASSET_ROSTERS.items():
        cache_root = root / "cache" / model["cache_repo_directory"]
        blobs_root = cache_root / "blobs"
        snapshot_root = cache_root / "snapshots" / model["revision"]
        blobs_root.mkdir(parents=True)
        snapshot_root.mkdir(parents=True)
        for row in model["files"]:
            payload = f"synthetic:{model_key}:{row['path']}\n".encode()
            digest = hashlib.sha256(payload).hexdigest()
            blob_id = (
                digest
                if "weight_payload" in row["role"]
                else hashlib.sha256(b"git-object:" + payload).hexdigest()[:40]
            )
            blob = blobs_root / blob_id
            blob.write_bytes(payload)
            (snapshot_root / row["path"]).symlink_to(blob)
    return root


def test_committed_contract_matches_builder_and_frozen_digest() -> None:
    contract, preregistration, analysis, resource, cell = _inputs()
    expected = build_capacity_jump_asset_binding_contract(
        preregistration=preregistration,
        analysis_contract=analysis,
        resource_amendment=resource,
        cell_amendment=cell,
    )
    report = _validate(contract)

    assert contract == expected
    assert canonical_json_sha256(contract) == CONTRACT_CANONICAL_SHA256
    assert report["valid"] is True
    assert report["errors"] == []
    assert report["contract_authority"] is False
    assert report["synthetic_conformance_only"] is True


def test_contract_binds_four_upstreams_and_commits_no_asset_hash_values() -> None:
    contract, *_ = _inputs()
    assert set(contract["upstream_bindings"]) == {
        "preregistration",
        "analysis_runner_contract",
        "resource_readiness_amendment",
        "cell_universe_amendment",
    }
    assert all(
        len(binding["canonical_sha256"]) == 64
        for binding in contract["upstream_bindings"].values()
    )
    for model in contract["asset_roster_contract"]["models"].values():
        assert all("sha256" not in row for row in model["files"])
    assert (
        contract["asset_roster_contract"][
            "model_asset_sha256_values_frozen_in_contract"
        ]
        is False
    )
    assert (
        contract["asset_roster_contract"][
            "null_or_placeholder_model_asset_hashes_permitted"
        ]
        is False
    )


def test_exact_models_revisions_roles_and_authority_are_frozen() -> None:
    contract, *_ = _inputs()
    models = contract["asset_roster_contract"]["models"]
    assert contract["asset_roster_contract"]["model_order"] == [
        "pythia410m",
        "pythia12b",
    ]
    assert models["pythia410m"]["model_id"] == "EleutherAI/pythia-410m-deduped"
    assert models["pythia410m"]["revision"] == (
        "c4fc8d586d62df497f1f9b69d66d3ca419992d3e"
    )
    assert models["pythia12b"]["model_id"] == "EleutherAI/pythia-12b-deduped"
    assert models["pythia12b"]["revision"] == (
        "39c1bd94f9dbe4ebd1d191f364cb33a2e5c47707"
    )
    assert [row["role"] for row in models["pythia410m"]["files"]] == [
        "model_configuration",
        "selected_model_weight_payload_1_of_1",
        "tokenizer_special_tokens",
        "tokenizer_definition",
        "tokenizer_configuration",
    ]
    boundary = contract["execution_boundary"]
    assert boundary["contract_authority"] is False
    assert boundary["real_model_cache_read_authorized"] is False
    assert boundary["real_snapshot_byte_attestation_authorized"] is False
    assert boundary["model_load_authorized"] is False
    assert boundary["model_inference_authorized"] is False
    assert boundary["capacity_one_shot_authorized"] is False
    assert boundary["synthetic_fake_snapshot_conformance_authorized"] is True


def test_validator_rejects_upstream_roster_authority_and_payload_mutation() -> None:
    contract, *_ = _inputs()
    tampered = deepcopy(contract)
    tampered["upstream_bindings"]["preregistration"]["canonical_sha256"] = "f" * 64
    tampered["asset_roster_contract"]["models"]["pythia12b"]["files"][0][
        "role"
    ] = "unfrozen_role"
    tampered["execution_boundary"]["real_model_cache_read_authorized"] = True
    tampered["results"] = {"asset_hash": "not-permitted"}
    report = _validate(tampered)

    assert report["valid"] is False
    assert "asset_binding_upstream_bindings_mismatch" in report["errors"]
    assert "asset_binding_roster_mismatch" in report["errors"]
    assert "asset_binding_execution_boundary_mismatch" in report["errors"]
    assert "asset_binding_contract_contains_result_or_payload_fields" in report["errors"]
    assert "asset_binding_contract_canonical_sha256_mismatch" in report["errors"]


def test_synthetic_fake_snapshot_package_streams_and_revalidates_bytes(
    tmp_path: Path,
) -> None:
    contract, *_ = _inputs()
    fixture_root = _write_fake_fixture(tmp_path / "fake-snapshot")
    package_dir = tmp_path / "outside-git-package"
    write_synthetic_asset_attestation_package(
        contract=contract,
        fixture_root=fixture_root,
        output_dir=package_dir,
        repo_root=REPO_ROOT,
    )
    report = validate_synthetic_asset_attestation_package(
        contract=contract,
        fixture_root=fixture_root,
        package_dir=package_dir,
        repo_root=REPO_ROOT,
    )

    assert report["valid"] is True
    assert report["errors"] == []
    attestation = load_json_object(package_dir / ATTESTATION_FILENAME)
    assert attestation["synthetic_only"] is True
    assert attestation["all_files_stream_hashed"] is True
    assert attestation["all_file_identities_stable"] is True
    assert attestation["all_symlink_identities_stable"] is True
    assert attestation["all_symlinks_contained"] is True
    assert attestation["real_model_cache_read"] is None
    assert attestation["real_model_cache_read_claimed"] is False
    assert all(
        len(row["sha256"]) == 64
        for model in attestation["models"]
        for row in model["files"]
    )
    assert {
        row["blob_id_kind"]
        for model in attestation["models"]
        for row in model["files"]
    } == {"git_object_id", "lfs_sha256"}
    manifest = load_json_object(package_dir / MANIFEST_FILENAME)
    assert manifest["exact_file_set"] == sorted(
        {ATTESTATION_FILENAME, MANIFEST_FILENAME}
    )
    assert manifest["capacity_one_shot_authorized"] is False


def test_synthetic_attestor_rejects_symlink_escape(tmp_path: Path) -> None:
    contract, *_ = _inputs()
    fixture_root = _write_fake_fixture(tmp_path / "fake-snapshot")
    model = MODEL_ASSET_ROSTERS["pythia410m"]
    snapshot = (
        fixture_root
        / "cache"
        / model["cache_repo_directory"]
        / "snapshots"
        / model["revision"]
    )
    escaped = tmp_path / "escaped"
    escaped.write_bytes(b"escaped synthetic bytes")
    link = snapshot / model["files"][0]["path"]
    link.unlink()
    link.symlink_to(escaped)

    with pytest.raises(ValueError, match="escapes blobs root"):
        write_synthetic_asset_attestation_package(
            contract=contract,
            fixture_root=fixture_root,
            output_dir=tmp_path / "rejected-package",
            repo_root=REPO_ROOT,
        )


def test_synthetic_attestor_rejects_symlinked_cache_parent(tmp_path: Path) -> None:
    contract, *_ = _inputs()
    fixture_root = _write_fake_fixture(tmp_path / "fake-snapshot")
    cache = fixture_root / "cache"
    escaped_cache = tmp_path / "escaped-cache"
    cache.rename(escaped_cache)
    cache.symlink_to(escaped_cache, target_is_directory=True)

    with pytest.raises(ValueError, match="cache directory is missing or symlinked"):
        write_synthetic_asset_attestation_package(
            contract=contract,
            fixture_root=fixture_root,
            output_dir=tmp_path / "rejected-parent-package",
            repo_root=REPO_ROOT,
        )


def test_synthetic_attestor_rejects_missing_marker(tmp_path: Path) -> None:
    contract, *_ = _inputs()
    unmarked = _write_fake_fixture(tmp_path / "unmarked")
    (unmarked / SYNTHETIC_FIXTURE_MARKER_FILENAME).unlink()
    with pytest.raises(ValueError, match="marker is missing"):
        write_synthetic_asset_attestation_package(
            contract=contract,
            fixture_root=unmarked,
            output_dir=tmp_path / "unmarked-package",
            repo_root=REPO_ROOT,
        )


def test_synthetic_attestor_rejects_symlink_swap_during_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract, *_ = _inputs()
    fixture_root = _write_fake_fixture(tmp_path / "symlink-swap")
    model = MODEL_ASSET_ROSTERS["pythia410m"]
    snapshot = (
        fixture_root
        / "cache"
        / model["cache_repo_directory"]
        / "snapshots"
        / model["revision"]
    )
    link = snapshot / model["files"][0]["path"]
    target = link.resolve(strict=True)
    escaped = tmp_path / "escaped-after-hash"
    escaped.write_bytes(b"escaped after hash")
    original = asset_binding._sha256_file

    def swap_link_after_hash(path: Path) -> str:
        digest = original(path)
        if path == target:
            link.unlink()
            link.symlink_to(escaped)
        return digest

    monkeypatch.setattr(asset_binding, "_sha256_file", swap_link_after_hash)
    with pytest.raises(ValueError, match="symlink changed while hashing"):
        write_synthetic_asset_attestation_package(
            contract=contract,
            fixture_root=fixture_root,
            output_dir=tmp_path / "symlink-swap-package",
            repo_root=REPO_ROOT,
        )


def test_synthetic_attestor_rejects_unstable_file_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract, *_ = _inputs()
    fixture_root = _write_fake_fixture(tmp_path / "unstable")
    original = asset_binding._sha256_file

    def mutate_after_hash(path: Path) -> str:
        digest = original(path)
        path.write_bytes(path.read_bytes() + b"mutation")
        return digest

    monkeypatch.setattr(asset_binding, "_sha256_file", mutate_after_hash)
    with pytest.raises(ValueError, match="changed while being stream hashed"):
        write_synthetic_asset_attestation_package(
            contract=contract,
            fixture_root=fixture_root,
            output_dir=tmp_path / "unstable-package",
            repo_root=REPO_ROOT,
        )


def test_package_validator_rejects_tampering_and_package_symlinks(
    tmp_path: Path,
) -> None:
    contract, *_ = _inputs()
    fixture_root = _write_fake_fixture(tmp_path / "fake-snapshot")
    package_dir = tmp_path / "package"
    write_synthetic_asset_attestation_package(
        contract=contract,
        fixture_root=fixture_root,
        output_dir=package_dir,
        repo_root=REPO_ROOT,
    )
    attestation_path = package_dir / ATTESTATION_FILENAME
    tampered = load_json_object(attestation_path)
    tampered["models"][0]["files"][0]["role"] = "tampered_role"
    attestation_path.write_text(json.dumps(tampered), encoding="utf-8")
    report = validate_synthetic_asset_attestation_package(
        contract=contract,
        fixture_root=fixture_root,
        package_dir=package_dir,
        repo_root=REPO_ROOT,
    )
    assert report["valid"] is False
    assert "pythia410m_synthetic_attestation_roster_mismatch" in report["errors"]
    assert "synthetic_asset_package_manifest_mismatch" in report["errors"]

    manifest = package_dir / MANIFEST_FILENAME
    manifest.unlink()
    manifest.symlink_to(attestation_path)
    report = validate_synthetic_asset_attestation_package(
        contract=contract,
        fixture_root=fixture_root,
        package_dir=package_dir,
        repo_root=REPO_ROOT,
    )
    assert report["valid"] is False
    assert "synthetic_asset_package_contains_symlink" in report["errors"]


def test_package_validator_rejects_empty_and_malformed_json_objects(
    tmp_path: Path,
) -> None:
    contract, *_ = _inputs()
    fixture_root = _write_fake_fixture(tmp_path / "fake-snapshot")
    empty_package = tmp_path / "empty-package"
    empty_package.mkdir()
    write_json_object(empty_package / ATTESTATION_FILENAME, {})
    write_json_object(empty_package / MANIFEST_FILENAME, {})

    report = validate_synthetic_asset_attestation_package(
        contract=contract,
        fixture_root=fixture_root,
        package_dir=empty_package,
        repo_root=REPO_ROOT,
    )
    assert report["valid"] is False
    assert "synthetic_attestation_model_order_mismatch" in report["errors"]
    assert "synthetic_asset_package_manifest_mismatch" in report["errors"]

    malformed_package = tmp_path / "malformed-package"
    write_synthetic_asset_attestation_package(
        contract=contract,
        fixture_root=fixture_root,
        output_dir=malformed_package,
        repo_root=REPO_ROOT,
    )
    attestation_path = malformed_package / ATTESTATION_FILENAME
    malformed = load_json_object(attestation_path)
    malformed["models"] = [None]
    write_json_object(attestation_path, malformed)
    manifest_path = malformed_package / MANIFEST_FILENAME
    manifest = load_json_object(manifest_path)
    manifest["attestation"]["sha256"] = hashlib.sha256(
        attestation_path.read_bytes()
    ).hexdigest()
    manifest["attestation"]["size_bytes"] = attestation_path.stat().st_size
    write_json_object(manifest_path, manifest)

    report = validate_synthetic_asset_attestation_package(
        contract=contract,
        fixture_root=fixture_root,
        package_dir=malformed_package,
        repo_root=REPO_ROOT,
    )
    assert report["valid"] is False
    assert "synthetic_attestation_model_order_mismatch" in report["errors"]
    assert "synthetic_attestation_model_row_not_object" in report["errors"]


def test_writer_refuses_inside_git_and_cli_remains_payload_free(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    contract, *_ = _inputs()
    fixture_root = _write_fake_fixture(tmp_path / "fake-snapshot")
    with pytest.raises(RuntimeError, match="inside repo"):
        write_synthetic_asset_attestation_package(
            contract=contract,
            fixture_root=fixture_root,
            output_dir=REPO_ROOT / ".forbidden-asset-package",
            repo_root=REPO_ROOT,
        )
    assert not (REPO_ROOT / ".forbidden-asset-package").exists()

    main(["--repo-root", str(REPO_ROOT)])
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["real_model_cache_read"] is False
    assert report["model_loaded"] is False
    assert report["model_inference_used"] is False
    assert report["capacity_one_shot_authorized"] is False
    assert report["scientific_claim_ready"] is False
