from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.neural_atlas_bundle import (
    CONTRACT_PATH,
    PACKAGE_FILE_SET,
    build_neural_atlas_bundle,
    load_neural_atlas_bundle,
    validate_neural_atlas_bundle,
    validate_neural_atlas_bundle_contract,
    write_neural_atlas_bundle,
)
from neural_geometry.neural_atlas_product_proof import collect_product_proof_surfaces

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CONTRACT_PATH)


@pytest.fixture(scope="module")
def surfaces() -> dict[str, dict[str, object]]:
    return collect_product_proof_surfaces(repo_root=REPO_ROOT)


@pytest.fixture(scope="module")
def bundle(
    contract: dict[str, object], surfaces: dict[str, dict[str, object]]
) -> dict[str, object]:
    return build_neural_atlas_bundle(contract=contract, surfaces=surfaces)


def test_bundle_contract_freezes_seven_routes_and_authority(
    contract: dict[str, object],
) -> None:
    validation = validate_neural_atlas_bundle_contract(contract)

    assert validation == {"valid": True, "errors": []}
    assert contract["authority_state"] == "VIEW_ONLY"
    assert contract["scientific_claim_ready"] is False
    assert contract["browser_network_access"] is False
    assert tuple(contract["package_file_set"]) == PACKAGE_FILE_SET
    assert contract["accessibility_requirements"] == {
        "document_language": "en",
        "main_landmark_id": "neural-atlas-main",
        "main_landmark_programmatically_focusable": True,
        "navigation_accessible_name": "Neural Atlas bundle navigation",
        "reduced_motion_policy": True,
        "responsive_viewports": [390, 1024, 1280],
        "route_status_live_region": True,
        "skip_link": True,
        "visible_focus_indicator": True,
    }
    assert contract["platform_shell_requirements"] == {
        "collapsed_mode_rail_width_px": 56,
        "context_bar": True,
        "evidence_posture_rail": True,
        "expanded_mode_rail_width_px": 224,
        "lens_controls_authority": "VIEW_ONLY_PRESENTATIONAL_FILTER",
        "observer_lattice_claim_label": (
            "INTERFACE_ROUTE_TOPOLOGY_NOT_MEASURED_NEURAL_GEOMETRY"
        ),
        "observer_lattice_text_equivalent": True,
        "responsive_bottom_dock_viewport_px": 800,
    }
    routes = contract["required_routes"]
    assert [route["screen"] for route in routes] == [
        "Overview",
        "Frames",
        "Atlas",
        "Shadows",
        "Tomology",
        "Reconstruction",
        "Evidence",
    ]


def test_bundle_is_exact_offline_and_within_static_budgets(
    contract: dict[str, object],
    surfaces: dict[str, dict[str, object]],
    bundle: dict[str, object],
) -> None:
    validation = validate_neural_atlas_bundle(
        contract=contract,
        surfaces=surfaces,
        bundle=bundle,
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["route_count"] == 7
    assert validation["screen_count"] == 7
    assert validation["total_html_bytes"] == 422242
    assert validation["accessibility_document_count"] == 5
    assert validation["responsive_viewports"] == [390, 1024, 1280]
    assert validation["total_html_bytes"] <= contract["performance_budgets"][  # type: ignore[index]
        "maximum_total_bundle_html_bytes"
    ]


def test_every_screen_route_has_a_local_target_and_shared_navigation(
    contract: dict[str, object], bundle: dict[str, object]
) -> None:
    html_files = bundle["html_files"]
    routes = contract["required_routes"]

    assert set(html_files) == {
        "index.html",
        "evidence_cockpit.html",
        "frame_shadow.html",
        "atlas_tomology.html",
        "reconstruction_playback.html",
    }
    for route in routes:
        target = route["href"].split("#", 1)[0]
        assert target in html_files
        for content in html_files.values():
            assert f'href="{route["href"]}"' in content
    for content in html_files.values():
        lower = content.lower()
        assert 'aria-label="neural atlas bundle navigation"' in lower
        assert "http://" not in lower
        assert "https://" not in lower
        assert "fetch(" not in lower
        assert "xmlhttprequest" not in lower
        assert "<iframe" not in lower
        assert "<embed" not in lower


def test_every_document_has_accessible_bundle_chrome_and_responsive_containment(
    bundle: dict[str, object],
) -> None:
    for content in bundle["html_files"].values():  # type: ignore[union-attr]
        lower = content.lower()
        assert lower.count('class="bundle-skip-link"') == 1
        assert lower.index('class="bundle-skip-link"') < lower.index(
            'data-neural-atlas-bundle="v1"'
        )
        assert lower.count('id="neural-atlas-main"') == 1
        assert 'id="neural-atlas-main" tabindex="-1"' in lower
        assert lower.count('id="neural-atlas-route-status"') == 1
        assert 'role="status" aria-live="polite" aria-atomic="true"' in lower
        assert "onclick=\"document.queryselector('main').focus()\"" in lower
        assert ".bundle-skip-link:focus-visible" in lower
        assert ".neural-atlas-platform-shell a:focus-visible" in lower
        assert 'class="bundle-mode-rail"' in lower
        assert 'class="bundle-context-bar"' in lower
        assert 'class="bundle-context-authority"' in lower
        assert lower.count('id="neural-atlas-context-screen"') == 1
        assert "body{padding:42px 0 0 56px!important}" in lower
        assert "grid-template-columns:repeat(7,minmax(54px,1fr))" in lower
        assert "@media(max-width:800px)" in lower
        assert "html,body{max-width:100%;min-width:0!important;overflow-x:hidden}" in lower
        assert "@media(prefers-reduced-motion:reduce)" in lower


def test_overview_is_a_bounded_observer_lattice_command_center(
    bundle: dict[str, object],
) -> None:
    overview = bundle["html_files"]["index.html"]  # type: ignore[index]

    assert 'class="atlas-command-grid"' in overview
    assert 'class="lattice-stage" data-lens="observer"' in overview
    assert (
        'data-claim-label="INTERFACE_ROUTE_TOPOLOGY_NOT_MEASURED_NEURAL_GEOMETRY"'
        in overview
    )
    assert 'data-lens-authority="VIEW_ONLY_PRESENTATIONAL_FILTER"' in overview
    assert 'aria-label="Observer Lattice presentation lens"' in overview
    assert "Text and table equivalent for the Observer Lattice" in overview
    assert 'class="evidence-posture"' in overview
    assert 'data-review-binding="new-receipt-required"' in overview
    assert "Presentation lenses change emphasis only." in overview
    assert "They do not rank, recompute, infer, or promote evidence." in overview
    assert overview.count('data-lens-mode="') == 3
    assert overview.count('data-lattice-route="') == 7
    assert "stage.dataset.lens=mode" in overview
    assert "candidate.setAttribute('aria-pressed'" in overview


def test_shared_router_activates_both_multi_instrument_surfaces(
    bundle: dict[str, object],
) -> None:
    html_files = bundle["html_files"]

    evidence = html_files["evidence_cockpit.html"]
    frame = html_files["frame_shadow.html"]
    atlas = html_files["atlas_tomology.html"]
    assert '<pre>${escapeHtml(markdown)}</pre></body></html>' in evidence
    assert evidence.rstrip().endswith("</script></body>\n</html>")
    assert 'const allowed=["frames","shadows"]' in frame
    assert 'const allowed=["atlas","tomology"]' in atlas
    assert "addEventListener('hashchange',activate)" in frame
    assert "addEventListener('hashchange',activate)" in atlas
    assert 'data-instrument="shadows"' in frame
    assert 'data-instrument="tomology"' in atlas
    assert 'const fallback="frames"' in frame
    assert 'const fallback="atlas"' in atlas
    assert 'data-instrument="frames" onclick="location.hash=\'frames\'"' in frame
    assert 'data-instrument="shadows" onclick="location.hash=\'shadows\'"' in frame
    assert 'data-instrument="atlas" onclick="location.hash=\'atlas\'"' in atlas
    assert 'data-instrument="tomology" onclick="location.hash=\'tomology\'"' in atlas
    assert "status.textContent=`Current view: ${labels[route]}`" in frame
    assert "contextScreen.textContent=labels[route]" in frame
    assert "document.title=`${labels[route]} — Neural Atlas v1`" in atlas
    assert "route==='evidence'" in evidence
    assert "scrollIntoView({block:'start'})" in evidence


def test_bundle_contract_rejects_authority_route_and_snapshot_drift(
    contract: dict[str, object],
) -> None:
    mutated = deepcopy(contract)
    mutated["scientific_claim_ready"] = True
    mutated["required_routes"][0]["href"] = "https://example.invalid/"  # type: ignore[index]
    mutated["source_snapshot_sha256"]["evidence_cockpit"] = "not-a-digest"  # type: ignore[index]
    mutated["accessibility_requirements"]["skip_link"] = False  # type: ignore[index]
    mutated["platform_shell_requirements"]["context_bar"] = False  # type: ignore[index]

    validation = validate_neural_atlas_bundle_contract(mutated)
    assert validation["valid"] is False
    assert "scientific_claim_authority_must_be_false" in validation["errors"]
    assert "route_href_invalid" in validation["errors"]
    assert "source_snapshot_digest_invalid" in validation["errors"]
    assert "accessibility_requirements_invalid" in validation["errors"]
    assert "platform_shell_requirements_invalid" in validation["errors"]


def test_bundle_package_round_trip(tmp_path: Path) -> None:
    output = tmp_path / "neural-atlas-v1"

    written = write_neural_atlas_bundle(repo_root=REPO_ROOT, output_dir=output)
    loaded = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=output)

    assert loaded == written
    assert {path.name for path in output.iterdir()} == set(PACKAGE_FILE_SET)
    assert loaded["authority_state"] == "VIEW_ONLY"
    assert len(loaded["routes"]) == 7


@pytest.mark.parametrize(
    ("path", "mutation"),
    [
        ("index.html", "text"),
        ("frame_shadow.html", "text"),
        ("manifest.json", "json"),
        ("validation.json", "json"),
    ],
)
def test_bundle_package_rejects_tampering(
    tmp_path: Path, path: str, mutation: str
) -> None:
    output = tmp_path / path.replace(".", "-")
    write_neural_atlas_bundle(repo_root=REPO_ROOT, output_dir=output)
    target = output / path
    if mutation == "json":
        payload = load_json_object(target)
        payload["tampered"] = True
        write_json_object(target, payload)
    else:
        target.write_text(target.read_text() + "\ntampered\n")

    with pytest.raises(ValueError):
        load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=output)


def test_bundle_package_rejects_extra_file_symlink_and_unsafe_destination(
    tmp_path: Path,
) -> None:
    output = tmp_path / "extra"
    write_neural_atlas_bundle(repo_root=REPO_ROOT, output_dir=output)
    (output / "extra.txt").write_text("not allowlisted")
    with pytest.raises(ValueError, match="file set mismatch"):
        load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=output)

    symlink_output = tmp_path / "symlink"
    write_neural_atlas_bundle(repo_root=REPO_ROOT, output_dir=symlink_output)
    target = symlink_output / "index.html"
    target.unlink()
    target.symlink_to(symlink_output / "evidence_cockpit.html")
    with pytest.raises(ValueError, match="unsafe paths"):
        load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=symlink_output)

    with pytest.raises(RuntimeError, match="inside repo"):
        write_neural_atlas_bundle(
            repo_root=REPO_ROOT,
            output_dir=REPO_ROOT / "neural-atlas-v1-bundle",
        )

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("user content")
    with pytest.raises(ValueError, match="absent or empty"):
        write_neural_atlas_bundle(repo_root=REPO_ROOT, output_dir=nonempty)
