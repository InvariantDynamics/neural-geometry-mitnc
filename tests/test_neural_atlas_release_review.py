from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.neural_atlas_bundle import (
    load_neural_atlas_bundle,
    write_neural_atlas_bundle,
)
from neural_geometry.neural_atlas_release_review import (
    CONTRACT_PATH,
    PACKAGE_FILE_SET,
    build_neural_atlas_release_review,
    load_neural_atlas_release_review_package,
    render_local_runtime_launch_instructions,
    render_release_review_markdown,
    validate_neural_atlas_release_review,
    validate_neural_atlas_release_review_contract,
    write_neural_atlas_release_review_package,
)
from neural_geometry.neural_atlas_runtime import (
    run_neural_atlas_runtime_probe,
    serve_neural_atlas_bundle,
    validate_neural_atlas_runtime_probe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CONTRACT_PATH)


@pytest.fixture()
def bundle_dir(tmp_path: Path) -> Path:
    output = tmp_path / "bundle"
    write_neural_atlas_bundle(repo_root=REPO_ROOT, output_dir=output)
    return output


def test_release_review_contract_freezes_non_authorizing_boundary(
    contract: dict[str, object],
) -> None:
    validation = validate_neural_atlas_release_review_contract(contract)

    assert validation == {"valid": True, "errors": []}
    assert tuple(contract["package_file_set"]) == PACKAGE_FILE_SET
    assert contract["hosted_environment_validated"] is False
    assert contract["independent_assistive_technology_review_complete"] is False
    assert contract["hosted_release_ready"] is False
    assert contract["tls_validated"] is False
    assert contract["release_authorized"] is False
    assert contract["scientific_claim_ready"] is False
    assert contract["authority_state"] == "VIEW_ONLY"


def test_release_review_contract_rejects_authority_and_bind_drift(
    contract: dict[str, object],
) -> None:
    mutated = deepcopy(contract)
    mutated["release_authorized"] = True
    mutated["scientific_claim_ready"] = True
    mutated["loopback_runtime"]["allowed_bind_hosts"].append("0.0.0.0")  # type: ignore[index]

    validation = validate_neural_atlas_release_review_contract(mutated)
    assert validation["valid"] is False
    assert "contract_authority_boundary_drift" in validation["errors"]
    assert "loopback_bind_policy_invalid" in validation["errors"]


def test_hardened_runtime_serves_exact_bundle_and_refuses_other_surface(
    bundle_dir: Path, contract: dict[str, object]
) -> None:
    required_headers = contract["loopback_runtime"][  # type: ignore[index]
        "required_response_headers"
    ]
    with serve_neural_atlas_bundle(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        release_contract=contract,
    ) as base_url:
        with urlopen(f"{base_url}/", timeout=5) as response:
            body = response.read()
            assert response.status == 200
            assert body == (bundle_dir / "index.html").read_bytes()
            assert response.headers["Content-Type"] == "text/html; charset=utf-8"
            for name, value in required_headers.items():
                assert response.headers[name] == value

        with urlopen(
            Request(f"{base_url}/index.html", method="HEAD"), timeout=5
        ) as response:
            assert response.status == 200
            assert response.read() == b""
            assert int(response.headers["Content-Length"]) == len(
                (bundle_dir / "index.html").read_bytes()
            )

        with pytest.raises(HTTPError) as not_found:
            urlopen(f"{base_url}/../not-allowlisted", timeout=5)
        assert not_found.value.code == 404

        with pytest.raises(HTTPError) as post:
            urlopen(
                Request(f"{base_url}/index.html", data=b"", method="POST"),
                timeout=5,
            )
        assert post.value.code == 405


def test_hardened_runtime_rejects_non_loopback_bind(
    bundle_dir: Path, contract: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="loopback"):
        with serve_neural_atlas_bundle(
            repo_root=REPO_ROOT,
            bundle_dir=bundle_dir,
            release_contract=contract,
            bind_host="0.0.0.0",
        ):
            pass


def test_runtime_probe_covers_routes_headers_hashes_and_negative_checks(
    bundle_dir: Path, contract: dict[str, object]
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    probe = run_neural_atlas_runtime_probe(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        release_contract=contract,
    )
    validation = validate_neural_atlas_runtime_probe(
        probe=probe,
        bundle_manifest=manifest,
        release_contract=contract,
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["route_count"] == 7
    assert [row["route_id"] for row in probe["route_results"]] == [
        "overview",
        "frames",
        "atlas",
        "shadows",
        "tomology",
        "reconstruction",
        "evidence",
    ]
    assert {row["status"] for row in probe["route_results"]} == {200}
    assert probe["negative_checks"]["non_allowlisted_path"]["status"] == 404
    assert probe["negative_checks"]["post_method"]["status"] == 405
    assert probe["hosted_environment_validated"] is False
    assert probe["tls_validated"] is False
    assert probe["release_authorized"] is False


def test_runtime_probe_tampering_fails_validation(
    bundle_dir: Path, contract: dict[str, object]
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    probe = run_neural_atlas_runtime_probe(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        release_contract=contract,
    )
    probe["route_results"][0]["body_sha256"] = "0" * 64
    probe["release_authorized"] = True

    validation = validate_neural_atlas_runtime_probe(
        probe=probe,
        bundle_manifest=manifest,
        release_contract=contract,
    )
    assert validation["valid"] is False
    assert "runtime_probe_route_invalid:overview" in validation["errors"]
    assert "runtime_probe_authority_boundary_drift" in validation["errors"]


def test_release_review_is_valid_no_go_with_external_blockers(
    bundle_dir: Path, contract: dict[str, object]
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    probe = run_neural_atlas_runtime_probe(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        release_contract=contract,
    )
    report = build_neural_atlas_release_review(
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        runtime_probe=probe,
        contract=contract,
    )
    validation = validate_neural_atlas_release_review(
        report=report,
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        runtime_probe=probe,
        contract=contract,
    )

    assert validation["valid"] is True
    assert report["recommendation"] == "NO_GO_HOSTED_RELEASE"
    assert report["local_pre_release_runtime_ready"] is True
    assert report["hosted_release_ready"] is False
    assert report["release_authorized"] is False
    assert report["scientific_claim_ready"] is False
    assert report["gate_summary"] == {
        "pass_count": 4,
        "fail_count": 0,
        "blocked_count": 3,
        "failed_gate_ids": [],
        "blocked_gate_ids": [
            "independent_assistive_technology_review",
            "hosted_environment_validation",
            "release_authority",
        ],
    }
    hosted_gate = next(
        gate
        for gate in report["gates"]
        if gate["gate_id"] == "hosted_environment_validation"
    )
    assert hosted_gate["evidence"]["hosting_target_selected"] is True
    assert hosted_gate["evidence"]["hosting_provider"] == "VERCEL"
    assert hosted_gate["blockers"] == [
        "protected_preview_not_deployed_or_validated"
    ]
    assert report["next_required_slice"] == (
        "authorize_protected_preview_deployment_and_schedule_independent_review"
    )


def test_release_review_rejects_forged_bundle_manifest(
    bundle_dir: Path, contract: dict[str, object]
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    probe = run_neural_atlas_runtime_probe(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        release_contract=contract,
    )
    manifest["authority_state"] = "EXECUTION_ALLOWED"

    with pytest.raises(ValueError, match="bundle manifest"):
        build_neural_atlas_release_review(
            repo_root=REPO_ROOT,
            bundle_manifest=manifest,
            runtime_probe=probe,
            contract=contract,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("recommendation", "GO_HOSTED_RELEASE"),
        ("hosted_release_ready", True),
        ("release_authorized", True),
        ("scientific_claim_ready", True),
    ],
)
def test_release_review_tampering_fails_exact_regeneration(
    bundle_dir: Path,
    contract: dict[str, object],
    field: str,
    value: object,
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    probe = run_neural_atlas_runtime_probe(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        release_contract=contract,
    )
    report = build_neural_atlas_release_review(
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        runtime_probe=probe,
        contract=contract,
    )
    report[field] = value

    validation = validate_neural_atlas_release_review(
        report=report,
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        runtime_probe=probe,
        contract=contract,
    )
    assert validation["valid"] is False
    assert "release_review_not_exact_regeneration" in validation["errors"]


def test_release_review_markdown_and_launch_preserve_boundary(
    bundle_dir: Path, contract: dict[str, object]
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    probe = run_neural_atlas_runtime_probe(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        release_contract=contract,
    )
    report = build_neural_atlas_release_review(
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        runtime_probe=probe,
        contract=contract,
    )

    markdown = render_release_review_markdown(report)
    launch = render_local_runtime_launch_instructions()
    assert "NO_GO_HOSTED_RELEASE" in markdown
    assert "independent_assistive_technology_review" in markdown
    assert "loopback-only" in launch
    assert "does not validate TLS" in launch


def test_release_review_package_round_trip(
    tmp_path: Path, bundle_dir: Path
) -> None:
    output = tmp_path / "release-review"

    written = write_neural_atlas_release_review_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        output_dir=output,
    )
    loaded = load_neural_atlas_release_review_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        review_dir=output,
    )

    assert loaded == written
    assert {path.name for path in output.iterdir()} == set(PACKAGE_FILE_SET)
    assert loaded["recommendation"] == "NO_GO_HOSTED_RELEASE"


@pytest.mark.parametrize(
    ("path", "mutation"),
    [
        ("runtime_probe.json", "json"),
        ("release_review.json", "json"),
        ("release_review.md", "text"),
        ("local_runtime_launch.md", "text"),
        ("validation.json", "json"),
    ],
)
def test_release_review_package_rejects_tampering(
    tmp_path: Path, bundle_dir: Path, path: str, mutation: str
) -> None:
    output = tmp_path / path.replace(".", "-")
    write_neural_atlas_release_review_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        output_dir=output,
    )
    target = output / path
    if mutation == "json":
        payload = load_json_object(target)
        payload["tampered"] = True
        write_json_object(target, payload)
    else:
        target.write_text(target.read_text() + "\ntampered\n")

    with pytest.raises(ValueError):
        load_neural_atlas_release_review_package(
            repo_root=REPO_ROOT,
            bundle_dir=bundle_dir,
            review_dir=output,
        )


def test_release_review_package_rejects_extra_symlink_and_unsafe_destination(
    tmp_path: Path, bundle_dir: Path
) -> None:
    output = tmp_path / "extra"
    write_neural_atlas_release_review_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        output_dir=output,
    )
    (output / "extra.txt").write_text("not allowlisted")
    with pytest.raises(ValueError, match="file set mismatch"):
        load_neural_atlas_release_review_package(
            repo_root=REPO_ROOT,
            bundle_dir=bundle_dir,
            review_dir=output,
        )

    symlink_output = tmp_path / "symlink"
    write_neural_atlas_release_review_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        output_dir=symlink_output,
    )
    target = symlink_output / "release_review.md"
    target.unlink()
    target.symlink_to(symlink_output / "local_runtime_launch.md")
    with pytest.raises(ValueError, match="unsafe paths"):
        load_neural_atlas_release_review_package(
            repo_root=REPO_ROOT,
            bundle_dir=bundle_dir,
            review_dir=symlink_output,
        )

    with pytest.raises(RuntimeError, match="inside repo"):
        write_neural_atlas_release_review_package(
            repo_root=REPO_ROOT,
            bundle_dir=bundle_dir,
            output_dir=REPO_ROOT / "release-review-output",
        )

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("user content")
    with pytest.raises(ValueError, match="absent or empty"):
        write_neural_atlas_release_review_package(
            repo_root=REPO_ROOT,
            bundle_dir=bundle_dir,
            output_dir=nonempty,
        )
