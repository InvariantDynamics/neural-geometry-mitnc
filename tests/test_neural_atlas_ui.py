from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import (
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.known_geometry_stage2g_v3_failure_review import (
    FAILURE_REVIEW_PATH,
    GENERATOR_SOURCE_PATH,
    build_failure_review,
)
from neural_geometry.neural_atlas_ui import (
    CONTRACT_PATH,
    PACKAGE_FILE_SET,
    PROHIBITED_HTML_SUBSTRINGS,
    READ_MODEL_SCHEMA_VERSION,
    WORKSPACE_MANIFEST_CONTRACT_PATH,
    build_stage2g_v3_failure_read_model,
    build_state_summary,
    build_ui_state_gallery_read_model,
    load_neural_atlas_workspace,
    render_evidence_cockpit,
    validate_evidence_cockpit_html,
    validate_neural_atlas_read_model,
    validate_read_model_contract,
    validate_workspace_manifest_contract,
    write_evidence_cockpit_package,
)
from neural_geometry.neural_atlas_view_state import (
    VIEW_STATE_CONTRACT_PATH,
    VIEW_STATE_PACKAGE_FILE_SET,
    build_neural_atlas_view_state,
    validate_neural_atlas_view_state,
    validate_neural_atlas_view_state_export,
    validate_view_state_contract,
    write_neural_atlas_view_state_export,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_GALLERY_PATH = Path("tests/fixtures/neural_atlas/ui_state_gallery_v1.json")


@pytest.fixture(scope="module")
def contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CONTRACT_PATH)


@pytest.fixture(scope="module")
def workspace_contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / WORKSPACE_MANIFEST_CONTRACT_PATH)


@pytest.fixture(scope="module")
def view_state_contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / VIEW_STATE_CONTRACT_PATH)


@pytest.fixture(scope="module")
def failure_review() -> dict[str, object]:
    return build_failure_review(
        failure_review_text=(REPO_ROOT / FAILURE_REVIEW_PATH).read_text(),
        generator_source_text=(REPO_ROOT / GENERATOR_SOURCE_PATH).read_text(),
    )


@pytest.fixture(scope="module")
def failure_read_model(
    failure_review: dict[str, object], contract: dict[str, object]
) -> dict[str, object]:
    return build_stage2g_v3_failure_read_model(
        failure_review=failure_review,
        contract=contract,
    )


def test_read_model_contract_is_fail_closed(contract: dict[str, object]) -> None:
    validation = validate_read_model_contract(contract)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert contract["scientific_claim_ready"] is False
    assert set(contract["ui_authority"].values()) == {False}  # type: ignore[union-attr]
    assert "research_execution" in contract["renderer_permissions"]["forbidden"]  # type: ignore[index]


def test_workspace_manifest_contract_is_fail_closed(
    workspace_contract: dict[str, object],
) -> None:
    validation = validate_workspace_manifest_contract(workspace_contract)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert workspace_contract["scientific_claim_ready"] is False
    assert workspace_contract["authority_state"] == "VIEW_ONLY"
    assert workspace_contract["raw_payloads_included"] is False
    assert workspace_contract["recursive_artifact_discovery"] is False


def test_stage2g_v3_adapter_preserves_valid_failure_state(
    failure_read_model: dict[str, object], contract: dict[str, object]
) -> None:
    validation = validate_neural_atlas_read_model(failure_read_model, contract)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert failure_read_model["schema_version"] == READ_MODEL_SCHEMA_VERSION
    assert failure_read_model["artifact_validity"] == "VALID"
    assert failure_read_model["gate_outcome"] == "FAIL"
    assert failure_read_model["evidence_maturity"] == "SYNTHETIC_DIAGNOSTIC"
    assert failure_read_model["authority_state"] == "EXECUTION_BLOCKED"
    assert failure_read_model["scientific_claim_ready"] is False
    assert failure_read_model["raw_payloads_rendered"] is False
    assert validation["research_recomputation_performed"] is False
    assert validation["raw_payloads_read"] is False


def test_stage2g_v3_adapter_exposes_pass_fail_and_blocked_without_pooling(
    failure_read_model: dict[str, object], contract: dict[str, object]
) -> None:
    cells = failure_read_model["gate_cells"]
    assert isinstance(cells, list)
    by_id = {cell["gate_id"]: cell for cell in cells}

    assert by_id["v3_runner_completion"]["gate_outcome"] == "PASS"
    assert by_id["v3_ps_ordering"]["gate_outcome"] == "PASS"
    assert by_id["v3_pse_ordering"]["gate_outcome"] == "PASS"
    assert by_id["v3_lgd_ordering"]["gate_outcome"] == "FAIL"
    assert by_id["v3_ood_error_limit"]["gate_outcome"] == "FAIL"
    assert by_id["v3_retry_authority"]["gate_outcome"] == "BLOCKED"
    assert by_id["v3_calibration_authority"]["gate_outcome"] == "BLOCKED"
    assert by_id["v3_model_authority"]["gate_outcome"] == "BLOCKED"
    assert {cell["split_role"] for cell in cells} == {"DEVELOPMENT"}
    assert failure_read_model["state_summary"] == build_state_summary(
        failure_read_model, contract
    )


def test_state_gallery_covers_every_gate_outcome(
    contract: dict[str, object],
) -> None:
    state_fixture = load_json_object(REPO_ROOT / STATE_GALLERY_PATH)
    read_model = build_ui_state_gallery_read_model(
        state_fixture=state_fixture,
        contract=contract,
    )
    validation = validate_neural_atlas_read_model(read_model, contract)

    assert validation["valid"] is True
    assert {cell["gate_outcome"] for cell in read_model["gate_cells"]} == set(
        contract["allowed_gate_outcomes"]
    )
    assert {cell["artifact_validity"] for cell in read_model["gate_cells"]} == {
        "INVALID",
        "VALID",
        "UNVALIDATED",
    }
    assert read_model["state_summary"]["gate_outcome_counts"] == {
        "PASS": 1,
        "FAIL": 2,
        "ABSTAIN": 1,
        "BLOCKED": 1,
        "MISSING": 1,
        "NOT_RUN": 1,
    }


def test_read_model_rejects_prohibited_raw_key(
    failure_read_model: dict[str, object], contract: dict[str, object]
) -> None:
    mutated = deepcopy(failure_read_model)
    mutated["source_bindings"][0]["prompt_text"] = "must never render"  # type: ignore[index]
    validation = validate_neural_atlas_read_model(mutated, contract)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_keys_present" in validation["errors"]
    assert validation["prohibited_key_paths"] == ["$.source_bindings[0].prompt_text"]


def test_read_model_rejects_source_digest_mismatch(
    failure_read_model: dict[str, object], contract: dict[str, object]
) -> None:
    mutated = deepcopy(failure_read_model)
    mutated["source_bindings"][0]["source_artifact_digest"] = "0" * 64  # type: ignore[index]
    validation = validate_neural_atlas_read_model(mutated, contract)

    assert validation["valid"] is False
    assert any(
        error.startswith("source_binding_digest_mismatch")
        for error in validation["errors"]
    )


def test_read_model_rejects_observer_frame_mutation(
    failure_read_model: dict[str, object], contract: dict[str, object]
) -> None:
    mutated = deepcopy(failure_read_model)
    mutated["observer_frames"][0]["projection"] = "undeclared_projection"  # type: ignore[index]
    validation = validate_neural_atlas_read_model(mutated, contract)

    assert validation["valid"] is False
    assert any(
        error.startswith("observer_frame_digest_mismatch")
        for error in validation["errors"]
    )


def test_read_model_rejects_unknown_source_binding(
    failure_read_model: dict[str, object], contract: dict[str, object]
) -> None:
    mutated = deepcopy(failure_read_model)
    mutated["gate_cells"][0]["source_binding_id"] = "missing_binding"  # type: ignore[index]
    validation = validate_neural_atlas_read_model(mutated, contract)

    assert validation["valid"] is False
    assert any(
        error.startswith("gate_cell_unknown_binding") for error in validation["errors"]
    )


def test_read_model_rejects_lineage_cycle(
    failure_read_model: dict[str, object], contract: dict[str, object]
) -> None:
    mutated = deepcopy(failure_read_model)
    first = mutated["lineage_nodes"][0]["artifact_id"]  # type: ignore[index]
    last = mutated["lineage_nodes"][-1]["artifact_id"]  # type: ignore[index]
    mutated["lineage_edges"].append(  # type: ignore[union-attr]
        {
            "from_artifact_id": last,
            "to_artifact_id": first,
            "relation": "BINDS",
        }
    )
    validation = validate_neural_atlas_read_model(mutated, contract)

    assert validation["valid"] is False
    assert "lineage_cycle_detected" in validation["errors"]


def test_read_model_rejects_primary_replication_pooling_role(
    failure_read_model: dict[str, object], contract: dict[str, object]
) -> None:
    mutated = deepcopy(failure_read_model)
    mutated["gate_cells"][0]["split_role"] = "POOLED_PRIMARY_REPLICATION"  # type: ignore[index]
    validation = validate_neural_atlas_read_model(mutated, contract)

    assert validation["valid"] is False
    assert "gate_cell_invalid_split:v3_runner_completion" in validation["errors"]


def test_read_model_rejects_state_summary_drift(
    failure_read_model: dict[str, object], contract: dict[str, object]
) -> None:
    mutated = deepcopy(failure_read_model)
    mutated["state_summary"]["gate_outcome_counts"]["FAIL"] = 0  # type: ignore[index]
    validation = validate_neural_atlas_read_model(mutated, contract)

    assert validation["valid"] is False
    assert "state_summary_mismatch" in validation["errors"]


def test_evidence_cockpit_renders_failure_first_instrument(
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
    view_state_contract: dict[str, object],
) -> None:
    content = render_evidence_cockpit(failure_read_model)
    validation = validate_evidence_cockpit_html(
        content,
        read_model=failure_read_model,
        contract=contract,
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert "Valid package, failed gate, preserved authority boundary" in content
    assert "High-noise LGD control inversion" in content
    assert "v3_lgd_ordering" in content
    assert "v3_retry_authority" in content
    assert "No research execution authority" in content
    assert "No metric recomputation" in content
    assert 'data-filter="FAIL"' in content
    assert 'aria-live="polite"' in content
    assert "@media print" in content
    assert "prefers-reduced-motion" in content
    assert "Metadata-only view-state export" in content
    assert "Reviewer annotation" in content
    assert "Export JSON" in content
    assert "Export HTML" in content
    assert "Export Markdown" in content
    assert "hidden failures 0" in content
    assert canonical_json_sha256(workspace_contract) in content
    assert canonical_json_sha256(view_state_contract) in content
    assert validation["browser_network_access_required"] is False
    assert all(token not in content.lower() for token in PROHIBITED_HTML_SUBSTRINGS)


def test_evidence_cockpit_renders_every_state_from_gallery(
    contract: dict[str, object],
) -> None:
    state_fixture = load_json_object(REPO_ROOT / STATE_GALLERY_PATH)
    read_model = build_ui_state_gallery_read_model(
        state_fixture=state_fixture,
        contract=contract,
    )
    content = render_evidence_cockpit(read_model)
    validation = validate_evidence_cockpit_html(
        content,
        read_model=read_model,
        contract=contract,
    )

    assert validation["valid"] is True
    for outcome in contract["allowed_gate_outcomes"]:
        assert f">{outcome}<" in content
    assert "Missing evidence" in content
    assert "Expected abstention" in content
    assert "Authority VIEW_ONLY" in content


def test_evidence_cockpit_validator_rejects_hidden_failure(
    failure_read_model: dict[str, object], contract: dict[str, object]
) -> None:
    content = render_evidence_cockpit(failure_read_model)
    mutated = content.replace("v3_lgd_ordering", "hidden_lgd_gate")
    validation = validate_evidence_cockpit_html(
        mutated,
        read_model=failure_read_model,
        contract=contract,
    )

    assert validation["valid"] is False
    assert "source_or_failure_state_not_visible" in validation["errors"]
    assert "evidence_cockpit_content_mismatch" in validation["errors"]


def test_evidence_cockpit_escapes_artifact_derived_html(
    failure_read_model: dict[str, object],
) -> None:
    mutated = deepcopy(failure_read_model)
    mutated["subject_ref"]["label"] = "<b>not markup</b>"  # type: ignore[index]
    content = render_evidence_cockpit(mutated)

    assert "&lt;b&gt;not markup&lt;/b&gt;" in content
    assert "<h1>Neural Atlas · <b>not markup</b>" not in content


def test_evidence_cockpit_package_writes_outside_git(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
) -> None:
    output_dir = tmp_path / "evidence-cockpit"
    result = write_evidence_cockpit_package(
        read_model=failure_read_model,
        contract=contract,
        workspace_contract=workspace_contract,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )

    assert result["valid"] is True
    assert (output_dir / "index.html").exists()
    assert (output_dir / "neural_atlas_read_model.json").exists()
    assert (output_dir / "workspace_manifest.json").exists()
    validation = load_json_object(output_dir / "validation.json")
    assert validation["valid"] is True
    assert validation["raw_payloads_packaged"] is False
    assert validation["research_recomputation_performed"] is False
    assert validation["file_set"] == list(PACKAGE_FILE_SET)

    loaded = load_neural_atlas_workspace(
        manifest_path=output_dir / "workspace_manifest.json",
        workspace_contract=workspace_contract,
        read_model_contract=contract,
    )
    assert loaded["valid"] is True
    assert loaded["workspace_id"] == failure_read_model["workspace_id"]
    assert loaded["read_model"] == failure_read_model
    assert loaded["raw_payloads_read"] is False
    assert loaded["recursive_artifact_discovery_performed"] is False
    assert loaded["research_recomputation_performed"] is False


def test_workspace_loader_rejects_digest_mutation(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
) -> None:
    output_dir = tmp_path / "digest-mutation"
    write_evidence_cockpit_package(
        read_model=failure_read_model,
        contract=contract,
        workspace_contract=workspace_contract,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )
    (output_dir / "neural_atlas_read_model.json").write_text("{}\n")

    with pytest.raises(ValueError, match="digest mismatch: READ_MODEL"):
        load_neural_atlas_workspace(
            manifest_path=output_dir / "workspace_manifest.json",
            workspace_contract=workspace_contract,
            read_model_contract=contract,
        )


def test_workspace_loader_rejects_manifest_path_traversal(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
) -> None:
    output_dir = tmp_path / "path-traversal"
    write_evidence_cockpit_package(
        read_model=failure_read_model,
        contract=contract,
        workspace_contract=workspace_contract,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )
    manifest_path = output_dir / "workspace_manifest.json"
    manifest = load_json_object(manifest_path)
    manifest["entries"][0]["path"] = "../index.html"  # type: ignore[index]
    write_json_object(manifest_path, manifest)

    with pytest.raises(ValueError, match="invalid workspace manifest"):
        load_neural_atlas_workspace(
            manifest_path=manifest_path,
            workspace_contract=workspace_contract,
            read_model_contract=contract,
        )


def test_workspace_loader_rejects_unmanifested_file(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
) -> None:
    output_dir = tmp_path / "unmanifested-file"
    write_evidence_cockpit_package(
        read_model=failure_read_model,
        contract=contract,
        workspace_contract=workspace_contract,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )
    (output_dir / "raw_activation.npy").write_bytes(b"not allowed")

    with pytest.raises(ValueError, match="file set does not match"):
        load_neural_atlas_workspace(
            manifest_path=output_dir / "workspace_manifest.json",
            workspace_contract=workspace_contract,
            read_model_contract=contract,
        )


def test_workspace_loader_rejects_symlinked_entry(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
) -> None:
    output_dir = tmp_path / "symlink-entry"
    write_evidence_cockpit_package(
        read_model=failure_read_model,
        contract=contract,
        workspace_contract=workspace_contract,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )
    cockpit_path = output_dir / "index.html"
    external_cockpit = tmp_path / "external-index.html"
    external_cockpit.write_text(cockpit_path.read_text())
    cockpit_path.unlink()
    cockpit_path.symlink_to(external_cockpit)

    with pytest.raises(ValueError, match="symlinks are not allowed: COCKPIT_HTML"):
        load_neural_atlas_workspace(
            manifest_path=output_dir / "workspace_manifest.json",
            workspace_contract=workspace_contract,
            read_model_contract=contract,
        )


def test_workspace_loader_rejects_manifest_read_model_identity_drift(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
) -> None:
    output_dir = tmp_path / "identity-drift"
    write_evidence_cockpit_package(
        read_model=failure_read_model,
        contract=contract,
        workspace_contract=workspace_contract,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )
    manifest_path = output_dir / "workspace_manifest.json"
    manifest = load_json_object(manifest_path)
    manifest["workspace_id"] = "different_workspace"
    write_json_object(manifest_path, manifest)

    with pytest.raises(ValueError, match="IDs do not match"):
        load_neural_atlas_workspace(
            manifest_path=manifest_path,
            workspace_contract=workspace_contract,
            read_model_contract=contract,
        )


def test_evidence_cockpit_package_rejects_repo_output(
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
) -> None:
    with pytest.raises(
        RuntimeError, match="refuse to write generated artifacts inside repo"
    ):
        write_evidence_cockpit_package(
            read_model=failure_read_model,
            contract=contract,
            workspace_contract=workspace_contract,
            output_dir=REPO_ROOT / "tests/fixtures/neural_atlas/generated",
            repo_root=REPO_ROOT,
        )


def test_evidence_cockpit_package_rejects_nonempty_destination(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
) -> None:
    output_dir = tmp_path / "nonempty"
    output_dir.mkdir()
    (output_dir / "stale.txt").write_text("stale")

    with pytest.raises(ValueError, match="absent or empty"):
        write_evidence_cockpit_package(
            read_model=failure_read_model,
            contract=contract,
            workspace_contract=workspace_contract,
            output_dir=output_dir,
            repo_root=REPO_ROOT,
        )


def _write_workspace_for_view_state(
    *,
    output_dir: Path,
    read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
) -> dict[str, object]:
    write_evidence_cockpit_package(
        read_model=read_model,
        contract=contract,
        workspace_contract=workspace_contract,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
    )
    return load_json_object(output_dir / "workspace_manifest.json")


def test_view_state_contract_is_fail_closed(
    view_state_contract: dict[str, object],
) -> None:
    validation = validate_view_state_contract(view_state_contract)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert view_state_contract["scientific_claim_ready"] is False
    assert view_state_contract["authority_state"] == "VIEW_ONLY"
    assert view_state_contract["raw_payloads_included"] is False
    assert view_state_contract["allowed_export_formats"] == [
        "JSON",
        "HTML",
        "MARKDOWN",
    ]
    assert view_state_contract["allowed_instruments"] == [
        "OVERVIEW",
        "ATLAS_FIELD",
    ]


def test_view_state_records_atlas_field_as_metadata_only_instrument(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
    view_state_contract: dict[str, object],
) -> None:
    manifest = _write_workspace_for_view_state(
        output_dir=tmp_path / "workspace",
        read_model=failure_read_model,
        contract=contract,
        workspace_contract=workspace_contract,
    )
    state = build_neural_atlas_view_state(
        read_model=failure_read_model,
        manifest=manifest,
        read_model_contract=contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
        selected_instrument="ATLAS_FIELD",
    )
    validation = validate_neural_atlas_view_state(
        state,
        read_model=failure_read_model,
        manifest=manifest,
        read_model_contract=contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
    )

    assert validation["valid"] is True
    assert state["selected_instrument"] == "ATLAS_FIELD"
    assert state["authority_state"] == "VIEW_ONLY"
    assert state["research_recomputation_performed"] is False


def test_view_state_preserves_selection_filter_and_hidden_failures(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
    view_state_contract: dict[str, object],
) -> None:
    manifest = _write_workspace_for_view_state(
        output_dir=tmp_path / "workspace",
        read_model=failure_read_model,
        contract=contract,
        workspace_contract=workspace_contract,
    )
    selected = failure_read_model["source_bindings"][0]  # type: ignore[index]
    state = build_neural_atlas_view_state(
        read_model=failure_read_model,
        manifest=manifest,
        read_model_contract=contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
        selected_binding_id=selected["source_binding_id"],
        filter_state="PASS",
        reviewer_annotations=["Verify the operational completion trace."],
    )
    validation = validate_neural_atlas_view_state(
        state,
        read_model=failure_read_model,
        manifest=manifest,
        read_model_contract=contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
    )

    assert validation["valid"] is True
    assert state["filters"] == {"gate_outcome": "PASS"}
    assert state["sort"] == {"field": "PROTOCOL_ORDER", "direction": "ASC"}
    assert state["visibility_summary"]["hidden_failure_count"] == 2  # type: ignore[index]
    assert state["visibility_summary"]["hidden_gate_count"] == 5  # type: ignore[index]
    selected_export = state["selected_mark"]["source_binding"]  # type: ignore[index]
    assert selected_export["source_artifact_digest"] == selected[
        "source_artifact_digest"
    ]
    assert selected_export["source_json_pointer"] == selected["source_json_pointer"]
    assert selected_export["observer_frame_id"] == selected["observer_frame_id"]
    annotation = state["reviewer_annotations"][0]  # type: ignore[index]
    assert annotation["classification"] == (
        "REVIEWER_ANNOTATION_NOT_SOURCE_EVIDENCE"
    )
    assert state["raw_payloads_included"] is False
    assert state["scientific_claim_ready"] is False


def test_view_state_is_deterministic_and_discloses_filtered_missing_evidence(
    tmp_path: Path,
    contract: dict[str, object],
    workspace_contract: dict[str, object],
    view_state_contract: dict[str, object],
) -> None:
    state_fixture = load_json_object(REPO_ROOT / STATE_GALLERY_PATH)
    read_model = build_ui_state_gallery_read_model(
        state_fixture=state_fixture,
        contract=contract,
    )
    manifest = _write_workspace_for_view_state(
        output_dir=tmp_path / "workspace",
        read_model=read_model,
        contract=contract,
        workspace_contract=workspace_contract,
    )
    kwargs = {
        "read_model": read_model,
        "manifest": manifest,
        "read_model_contract": contract,
        "workspace_contract": workspace_contract,
        "view_state_contract": view_state_contract,
        "filter_state": "FAIL",
    }

    first = build_neural_atlas_view_state(**kwargs)
    second = build_neural_atlas_view_state(**kwargs)

    assert first == second
    assert first["visibility_summary"]["visible_gate_count"] == 2  # type: ignore[index]
    assert first["visibility_summary"]["hidden_failure_count"] == 0  # type: ignore[index]
    assert first["visibility_summary"]["hidden_missing_count"] == 1  # type: ignore[index]


@pytest.mark.parametrize(
    ("mutator", "expected_error"),
    [
        (
            lambda state: state.update({"authority_state": "EXECUTION_ALLOWED"}),
            "invalid_view_state_boundary:authority_state",
        ),
        (
            lambda state: state["reviewer_annotations"][0].update(  # type: ignore[index]
                {"classification": "SOURCE_EVIDENCE"}
            ),
            "reviewer_annotation_claim_upgrade",
        ),
        (
            lambda state: state.update({"prompt_text": "raw content"}),
            "prohibited_raw_payload_keys_present",
        ),
    ],
)
def test_view_state_rejects_authority_claim_and_raw_payload_mutation(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
    view_state_contract: dict[str, object],
    mutator: object,
    expected_error: str,
) -> None:
    manifest = _write_workspace_for_view_state(
        output_dir=tmp_path / "workspace",
        read_model=failure_read_model,
        contract=contract,
        workspace_contract=workspace_contract,
    )
    state = build_neural_atlas_view_state(
        read_model=failure_read_model,
        manifest=manifest,
        read_model_contract=contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
        reviewer_annotations=["Independent reviewer note."],
    )
    mutator(state)  # type: ignore[operator]
    validation = validate_neural_atlas_view_state(
        state,
        read_model=failure_read_model,
        manifest=manifest,
        read_model_contract=contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
    )

    assert validation["valid"] is False
    assert expected_error in validation["errors"]


def test_view_state_export_round_trips_and_rejects_tampering(
    tmp_path: Path,
    failure_read_model: dict[str, object],
    contract: dict[str, object],
    workspace_contract: dict[str, object],
    view_state_contract: dict[str, object],
) -> None:
    manifest = _write_workspace_for_view_state(
        output_dir=tmp_path / "workspace",
        read_model=failure_read_model,
        contract=contract,
        workspace_contract=workspace_contract,
    )
    state = build_neural_atlas_view_state(
        read_model=failure_read_model,
        manifest=manifest,
        read_model_contract=contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
        filter_state="BLOCKED",
    )
    export_dir = tmp_path / "view-state-export"
    result = write_neural_atlas_view_state_export(
        view_state=state,
        read_model=failure_read_model,
        manifest=manifest,
        read_model_contract=contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
        output_dir=export_dir,
        repo_root=REPO_ROOT,
    )

    assert result["valid"] is True
    assert set(path.name for path in export_dir.iterdir()) == set(
        VIEW_STATE_PACKAGE_FILE_SET
    )
    assert result["hidden_failure_count"] == 2
    assert "Hidden failures: **2**" in (export_dir / "view_state.md").read_text()
    assert "@media print" in (export_dir / "view_state.html").read_text()
    assert "https://" not in (export_dir / "view_state.html").read_text()
    second_export_dir = tmp_path / "view-state-export-repeat"
    write_neural_atlas_view_state_export(
        view_state=state,
        read_model=failure_read_model,
        manifest=manifest,
        read_model_contract=contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
        output_dir=second_export_dir,
        repo_root=REPO_ROOT,
    )
    assert {
        path.name: path.read_bytes() for path in export_dir.iterdir()
    } == {
        path.name: path.read_bytes() for path in second_export_dir.iterdir()
    }
    (export_dir / "view_state.md").write_text("tampered\n")

    with pytest.raises(ValueError, match="Markdown content mismatch"):
        validate_neural_atlas_view_state_export(
            export_dir=export_dir,
            read_model=failure_read_model,
            manifest=manifest,
            read_model_contract=contract,
            workspace_contract=workspace_contract,
            view_state_contract=view_state_contract,
        )


def test_stage2g_adapter_rejects_authority_mutation(
    failure_review: dict[str, object], contract: dict[str, object]
) -> None:
    mutated = deepcopy(failure_review)
    mutated["v3_retry_authorized"] = True

    with pytest.raises(ValueError, match="refuses a retry-authorized source"):
        build_stage2g_v3_failure_read_model(
            failure_review=mutated,
            contract=contract,
        )
