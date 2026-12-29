from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.neural_atlas_frame_shadow import (
    CONTRACT_PATH,
    PACKAGE_FILE_SET,
    READ_MODEL_CLAIM_CLASSIFICATION,
    READ_MODEL_EVIDENCE_CLASS,
    READ_MODEL_SCHEMA_VERSION,
    build_frame_shadow_read_model,
    load_frame_shadow_package,
    render_frame_shadow_instruments,
    validate_frame_shadow_contract,
    validate_frame_shadow_html,
    validate_frame_shadow_read_model,
    write_frame_shadow_package,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = Path("tests/fixtures/neural_atlas/frame_shadow_gallery_v1.json")


@pytest.fixture(scope="module")
def contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CONTRACT_PATH)


@pytest.fixture(scope="module")
def fixture() -> dict[str, object]:
    return load_json_object(REPO_ROOT / FIXTURE_PATH)


@pytest.fixture(scope="module")
def read_model(
    fixture: dict[str, object], contract: dict[str, object]
) -> dict[str, object]:
    return build_frame_shadow_read_model(fixture=fixture, contract=contract)


def test_frame_shadow_contract_is_fail_closed(contract: dict[str, object]) -> None:
    validation = validate_frame_shadow_contract(contract)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert contract["scientific_claim_ready"] is False
    assert contract["authority_state"] == "VIEW_ONLY"
    assert contract["raw_payloads_included"] is False
    assert contract["browser_network_access"] is False
    assert tuple(contract["package_file_set"]) == PACKAGE_FILE_SET


def test_frame_shadow_adapter_preserves_declared_frames_and_lanes(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    validation = validate_frame_shadow_read_model(
        read_model,
        contract=contract,
        fixture=fixture,
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert read_model["schema_version"] == READ_MODEL_SCHEMA_VERSION
    assert read_model["evidence_class"] == READ_MODEL_EVIDENCE_CLASS
    assert read_model["claim_classification"] == READ_MODEL_CLAIM_CLASSIFICATION
    assert read_model["scientific_claim_ready"] is False
    assert read_model["authority_state"] == "VIEW_ONLY"
    assert read_model["raw_payloads_included"] is False
    assert read_model["research_recomputation_performed"] is False
    assert validation["frame_count"] == 3
    assert validation["comparison_count"] == 3
    assert validation["metric_cell_count"] == 15
    assert validation["topology_cell_count"] == 3
    assert {frame["role"] for frame in read_model["observer_frames"]} == {  # type: ignore[union-attr]
        "PRESERVING",
        "DESTRUCTIVE",
        "CONTROL",
    }
    assert {cell["endpoint_family"] for cell in read_model["metric_cells"]} == {  # type: ignore[union-attr]
        "DISTANCE",
        "LOCAL_ORDER",
        "COVERAGE",
        "STABILITY",
    }
    assert all(
        "endpoint_family" not in cell for cell in read_model["topology_cells"]  # type: ignore[union-attr]
    )


def test_compatible_and_incompatible_comparisons_remain_explicit(
    read_model: dict[str, object],
) -> None:
    comparisons = {
        item["comparison_id"]: item for item in read_model["comparisons"]  # type: ignore[union-attr]
    }

    assert comparisons["identity_vs_collapse"]["compatibility"] == "COMPATIBLE"
    assert comparisons["identity_vs_collapse"]["incompatibility_reasons"] == []
    assert comparisons["identity_vs_angular_control"]["compatibility"] == (
        "INCOMPATIBLE_UNITS"
    )
    assert comparisons["identity_vs_angular_control"]["incompatibility_reasons"]
    assert {item["numeric_deltas_authorized"] for item in comparisons.values()} == {
        False
    }
    assert {item["split_role"] for item in comparisons.values()} == {"CONTRACT_ONLY"}


def test_missing_blocked_and_abstain_cells_contain_no_imputed_values(
    read_model: dict[str, object],
) -> None:
    cells = read_model["metric_cells"]
    nonmeasured = [
        cell
        for cell in cells  # type: ignore[union-attr]
        if cell["cell_state"] in {"MISSING", "BLOCKED", "ABSTAIN", "NOT_APPLICABLE"}
    ]

    assert {cell["cell_state"] for cell in nonmeasured} == {
        "MISSING",
        "BLOCKED",
        "ABSTAIN",
        "NOT_APPLICABLE",
    }
    assert all(cell["value"] is None for cell in nonmeasured)
    assert all(cell["interval_lower"] is None for cell in nonmeasured)
    assert all(cell["interval_upper"] is None for cell in nonmeasured)
    assert all(cell["interval_level"] is None for cell in nonmeasured)


@pytest.mark.parametrize(
    ("mutator", "expected_error"),
    [
        (
            lambda model: model["observer_frames"][0].update(  # type: ignore[index]
                {"projection": "mutated_projection"}
            ),
            "frame_digest_mismatch:frame_identity_preserving",
        ),
        (
            lambda model: model["comparisons"][0].update(  # type: ignore[index]
                {"compatibility": "INCOMPATIBLE_UNITS"}
            ),
            "comparison_compatibility_mismatch:identity_vs_collapse",
        ),
        (
            lambda model: model["comparisons"][0].update(  # type: ignore[index]
                {"numeric_deltas_authorized": True}
            ),
            "numeric_delta_authority_present:identity_vs_collapse",
        ),
        (
            lambda model: model["metric_cells"][0].update(  # type: ignore[index]
                {"interval_lower": 0.99, "interval_upper": 0.2}
            ),
            "invalid_metric_interval_or_axis:metric_PS_v1_frame_angular_control",
        ),
        (
            lambda model: model.update({"prompt_text": "raw prompt must fail"}),
            "prohibited_raw_payload_keys_present",
        ),
    ],
)
def test_frame_shadow_validator_rejects_contract_drift(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
    mutator: object,
    expected_error: str,
) -> None:
    mutated = deepcopy(read_model)
    mutator(mutated)  # type: ignore[operator]
    validation = validate_frame_shadow_read_model(
        mutated,
        contract=contract,
        fixture=fixture,
    )

    assert validation["valid"] is False
    assert expected_error in validation["errors"]


def test_validator_rejects_primary_replication_pooling(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    mutated = deepcopy(read_model)
    frames = mutated["observer_frames"]
    comparisons = mutated["comparisons"]
    frames[0]["split_role"] = "PRIMARY"  # type: ignore[index]
    frame_without_digest = {  # type: ignore[index]
        key: value for key, value in frames[0].items() if key != "canonical_sha256"
    }
    from neural_geometry.artifact_io import canonical_json_sha256

    frames[0]["canonical_sha256"] = canonical_json_sha256(frame_without_digest)  # type: ignore[index]
    comparisons[0]["split_role"] = "PRIMARY"  # type: ignore[index]

    validation = validate_frame_shadow_read_model(
        mutated,
        contract=contract,
        fixture=fixture,
    )

    assert validation["valid"] is False
    assert "comparison_pools_split_roles:identity_vs_collapse" in validation["errors"]


def test_frame_shadow_renderer_has_equivalent_tables_and_boundaries(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    content = render_frame_shadow_instruments(read_model)
    validation = validate_frame_shadow_html(
        content,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert 'id="frame-a"' in content
    assert 'id="frame-b"' in content
    assert "COMPATIBLE" in content
    assert "INCOMPATIBLE_UNITS" in content
    assert "Aligned metric intervals" in content
    assert "Local-order lane" in content
    assert "Topology lane" in content
    assert "Table equivalent · frame comparison" in content
    assert "Table equivalent · topology lane" in content
    assert "Table equivalent · aggregate Shadow Map" in content
    assert "No auto-ranked winner" in content
    assert "No metric recomputation" in content
    assert "Primary and replication remain separate" in content
    assert "prefers-reduced-motion" in content
    assert "@media print" in content
    assert validation["browser_network_access_required"] is False
    assert all(token not in content.lower() for token in ("http://", "https://", "fetch("))


def test_frame_shadow_html_validator_rejects_hidden_state(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    content = render_frame_shadow_instruments(read_model)
    mutated = content.replace("No auto-ranked winner", "Winner selected")
    validation = validate_frame_shadow_html(
        mutated,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )

    assert validation["valid"] is False
    assert "missing_required_frame_shadow_sections" in validation["errors"]
    assert "frame_shadow_html_content_mismatch" in validation["errors"]


def test_frame_shadow_package_is_deterministic_and_round_trips(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    result = write_frame_shadow_package(
        read_model=read_model,
        contract=contract,
        fixture=fixture,
        output_dir=first,
        repo_root=REPO_ROOT,
    )
    write_frame_shadow_package(
        read_model=read_model,
        contract=contract,
        fixture=fixture,
        output_dir=second,
        repo_root=REPO_ROOT,
    )

    assert result["valid"] is True
    assert result["raw_payloads_read"] is False
    assert result["research_recomputation_performed"] is False
    assert set(path.name for path in first.iterdir()) == set(PACKAGE_FILE_SET)
    assert {path.name: path.read_bytes() for path in first.iterdir()} == {
        path.name: path.read_bytes() for path in second.iterdir()
    }
    loaded = load_frame_shadow_package(
        manifest_path=first / "manifest.json",
        contract=contract,
        fixture=fixture,
    )
    assert loaded["read_model"] == read_model


def test_frame_shadow_loader_rejects_digest_tamper(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    output = tmp_path / "tamper"
    write_frame_shadow_package(
        read_model=read_model,
        contract=contract,
        fixture=fixture,
        output_dir=output,
        repo_root=REPO_ROOT,
    )
    (output / "index.html").write_text("tampered")

    with pytest.raises(ValueError, match="digest mismatch: INSTRUMENT_HTML"):
        load_frame_shadow_package(
            manifest_path=output / "manifest.json",
            contract=contract,
            fixture=fixture,
        )


def test_frame_shadow_loader_rejects_undeclared_file(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    output = tmp_path / "extra"
    write_frame_shadow_package(
        read_model=read_model,
        contract=contract,
        fixture=fixture,
        output_dir=output,
        repo_root=REPO_ROOT,
    )
    (output / "activations.npy").write_bytes(b"not allowed")

    with pytest.raises(ValueError, match="file set does not match"):
        load_frame_shadow_package(
            manifest_path=output / "manifest.json",
            contract=contract,
            fixture=fixture,
        )


def test_frame_shadow_package_rejects_repo_and_nonempty_outputs(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    with pytest.raises(RuntimeError, match="refuse to write generated artifacts"):
        write_frame_shadow_package(
            read_model=read_model,
            contract=contract,
            fixture=fixture,
            output_dir=REPO_ROOT / "tests/fixtures/neural_atlas/generated-frame-shadow",
            repo_root=REPO_ROOT,
        )
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "stale.txt").write_text("stale")
    with pytest.raises(ValueError, match="absent or empty"):
        write_frame_shadow_package(
            read_model=read_model,
            contract=contract,
            fixture=fixture,
            output_dir=nonempty,
            repo_root=REPO_ROOT,
        )


def test_frame_shadow_loader_rejects_stale_receipt(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    output = tmp_path / "stale-receipt"
    write_frame_shadow_package(
        read_model=read_model,
        contract=contract,
        fixture=fixture,
        output_dir=output,
        repo_root=REPO_ROOT,
    )
    receipt_path = output / "validation.json"
    receipt = load_json_object(receipt_path)
    receipt["research_recomputation_performed"] = True
    write_json_object(receipt_path, receipt)
    manifest_path = output / "manifest.json"
    manifest = load_json_object(manifest_path)
    from hashlib import sha256

    manifest["entries"][2]["sha256"] = sha256(receipt_path.read_bytes()).hexdigest()  # type: ignore[index]
    write_json_object(manifest_path, manifest)

    with pytest.raises(ValueError, match="receipt is stale or invalid"):
        load_frame_shadow_package(
            manifest_path=manifest_path,
            contract=contract,
            fixture=fixture,
        )
