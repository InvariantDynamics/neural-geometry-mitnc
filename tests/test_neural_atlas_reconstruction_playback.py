from __future__ import annotations

import hashlib
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.neural_atlas_reconstruction_playback import (
    CONTRACT_PATH,
    PACKAGE_FILE_SET,
    READ_MODEL_CLAIM_CLASSIFICATION,
    READ_MODEL_EVIDENCE_CLASS,
    READ_MODEL_SCHEMA_VERSION,
    build_reconstruction_playback_read_model,
    load_reconstruction_playback_package,
    render_reconstruction_playback,
    validate_reconstruction_playback_contract,
    validate_reconstruction_playback_html,
    validate_reconstruction_playback_read_model,
    write_reconstruction_playback_package,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = Path(
    "tests/fixtures/neural_atlas/reconstruction_playback_gallery_v1.json"
)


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
    return build_reconstruction_playback_read_model(
        fixture=fixture, contract=contract
    )


def test_reconstruction_contract_is_fail_closed(contract: dict[str, object]) -> None:
    validation = validate_reconstruction_playback_contract(contract)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert contract["authority_state"] == "PLAYBACK_ONLY"
    assert contract["scientific_claim_ready"] is False
    assert contract["raw_payloads_included"] is False
    assert contract["research_recomputation_allowed"] is False
    assert contract["live_acquisition_allowed"] is False
    assert tuple(contract["package_file_set"]) == PACKAGE_FILE_SET


def test_adapter_builds_complete_synthetic_playback(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    validation = validate_reconstruction_playback_read_model(
        read_model, contract=contract, fixture=fixture
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert read_model["schema_version"] == READ_MODEL_SCHEMA_VERSION
    assert read_model["evidence_class"] == READ_MODEL_EVIDENCE_CLASS
    assert read_model["claim_classification"] == READ_MODEL_CLAIM_CLASSIFICATION
    assert read_model["authority_state"] == "PLAYBACK_ONLY"
    assert read_model["scientific_claim_ready"] is False
    assert read_model["research_recomputation_performed"] is False
    assert read_model["live_acquisition_authorized"] is False
    assert validation["case_count"] == 3
    assert validation["candidate_count"] == 9
    assert validation["heldout_metric_count"] == 8
    assert validation["source_binding_count"] == 32


def test_failure_case_is_default_and_visibly_preserved(
    read_model: dict[str, object],
) -> None:
    cases = {item["case_id"]: item for item in read_model["cases"]}  # type: ignore[union-attr]

    assert read_model["default_case_id"] == "line_gap_control_failure"
    failure = cases["line_gap_control_failure"]
    assert failure["case_state"] == "PLAYBACK_FAILED_CONTROL"
    assert failure["acquisition_playback"]["acquisition_state"] == (
        "PLAYED_BACK_BELOW_CONTROL"
    )
    assert failure["named_control"]["comparison_outcome"] == (
        "ACTIVE_BELOW_NAMED_CONTROL"
    )
    assert failure["acquisition_playback"]["actual_entropy_reduction"] < (
        failure["named_control"]["mean_actual_entropy_reduction"]
    )


def test_candidates_are_inferred_not_true_and_ambiguity_remains(
    read_model: dict[str, object],
) -> None:
    cases = read_model["cases"]
    scored_cases = [
        case
        for case in cases  # type: ignore[union-attr]
        if case["case_state"] != "PLAYBACK_INSUFFICIENT_EVIDENCE"
    ]

    assert all(
        candidate["inferred_structure"] is True and candidate["latent_truth"] is False
        for case in cases  # type: ignore[union-attr]
        for candidate in case["candidates"]
    )
    assert all(
        abs(sum(candidate["posterior_probability"] for candidate in case["candidates"]) - 1.0)
        < 1e-9
        for case in scored_cases
    )
    assert any(
        candidate["candidate_state"] == "AMBIGUOUS"
        for case in scored_cases
        for candidate in case["candidates"]
    )


def test_named_control_limitation_is_exact(read_model: dict[str, object]) -> None:
    for case in read_model["cases"]:  # type: ignore[union-attr]
        control = case["named_control"]
        assert control["control_id"] == "mean_enumerated_available_action_outcome"
        assert control["independent_random_policy_experiment"] is False


def test_insufficient_case_contains_no_imputed_scores_or_actions(
    read_model: dict[str, object],
) -> None:
    case = next(
        item
        for item in read_model["cases"]  # type: ignore[union-attr]
        if item["case_state"] == "PLAYBACK_INSUFFICIENT_EVIDENCE"
    )

    assert all(candidate["rank"] is None for candidate in case["candidates"])
    assert all(candidate["score"] is None for candidate in case["candidates"])
    assert all(metric["value"] is None for metric in case["heldout_diagnostics"])
    assert case["acquisition_playback"]["action_id"] is None
    assert case["named_control"]["mean_actual_entropy_reduction"] is None
    assert case["next_observation"]["state"] == "UNAVAILABLE"
    assert case["next_observation"]["action_id"] is None


@pytest.mark.parametrize(
    ("mutator", "expected_error"),
    [
        (
            lambda model: model["observer_frame"].update({"projection": "invented"}),  # type: ignore[union-attr]
            "observer_frame_drift",
        ),
        (
            lambda model: model["cases"][0]["coverage_summary"].update({"coverage_fraction": 0.99}),  # type: ignore[index,union-attr]
            "coverage_fraction_drift:cycle_two_branches",
        ),
        (
            lambda model: model["cases"][0]["candidates"][0].update({"latent_truth": True}),  # type: ignore[index,union-attr]
            "candidate_claim_boundary_invalid:cycle_two_branches:cycle_with_two_branches",
        ),
        (
            lambda model: model["cases"][0]["candidates"][0].update({"posterior_probability": 0.60}),  # type: ignore[index,union-attr]
            "candidate_probability_sum_invalid:cycle_two_branches",
        ),
        (
            lambda model: model["cases"][2]["candidates"][0].update({"score": 0.8}),  # type: ignore[index,union-attr]
            "unscored_candidate_has_values:tree_missing_leaf_insufficient:tree",
        ),
        (
            lambda model: model["cases"][0]["named_control"].update({"independent_random_policy_experiment": True}),  # type: ignore[index,union-attr]
            "control_claim_upgrade:cycle_two_branches",
        ),
        (
            lambda model: model["cases"][0]["acquisition_playback"].update({"actual_entropy_reduction": 0.40}),  # type: ignore[index,union-attr]
            "acquisition_entropy_reduction_drift:cycle_two_branches",
        ),
        (
            lambda model: model.update({"coordinates": [[0.0, 1.0]]}),
            "prohibited_raw_key:$.coordinates",
        ),
    ],
)
def test_validator_rejects_drift_claim_upgrades_and_raw_payloads(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
    mutator: object,
    expected_error: str,
) -> None:
    mutated = deepcopy(read_model)
    mutator(mutated)  # type: ignore[operator]

    validation = validate_reconstruction_playback_read_model(
        mutated, contract=contract, fixture=fixture
    )

    assert validation["valid"] is False
    assert expected_error in validation["errors"]


def test_renderer_exposes_playback_views_tables_and_boundaries(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    content = render_reconstruction_playback(read_model)
    validation = validate_reconstruction_playback_html(
        content, read_model=read_model, contract=contract, fixture=fixture
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert 'id="case-select"' in content
    assert "SYNTHETIC" in content
    assert "PLAYBACK_ONLY" in content
    assert "Partial-geography coverage" in content
    assert "Inferred candidate set" in content
    assert "Held-out diagnostic metrics" in content
    assert "One-step acquisition playback" in content
    assert "Active choice versus named control" in content
    assert "not an independent random-policy experiment" in content
    assert "Candidate geometry = inferred synthetic structure, never latent truth" in content
    assert "No run button or execution endpoint" in content
    assert content.count("Table equivalent") >= 18
    assert "Content-Security-Policy" in content
    assert "prefers-reduced-motion" in content
    assert "@media print" in content
    assert validation["browser_network_access_required"] is False
    assert validation["live_acquisition_authorized"] is False
    assert all(token not in content.lower() for token in ("http://", "https://", "fetch("))


def test_html_validator_rejects_boundary_drift(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    content = render_reconstruction_playback(read_model)
    mutated = content.replace("PLAYBACK_ONLY", "EXECUTE")

    validation = validate_reconstruction_playback_html(
        mutated, read_model=read_model, contract=contract, fixture=fixture
    )

    assert validation["valid"] is False
    assert "html_not_exact_regeneration" in validation["errors"]
    assert "required_html_text_missing:PLAYBACK_ONLY" in validation["errors"]


def test_package_is_deterministic_and_round_trips(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    for output_dir in (first, second):
        write_reconstruction_playback_package(
            repo_root=REPO_ROOT,
            output_dir=output_dir,
            read_model=read_model,
            contract=contract,
            fixture=fixture,
        )

    assert {path.name for path in first.iterdir()} == set(PACKAGE_FILE_SET)
    assert {path.name: path.read_bytes() for path in first.iterdir()} == {
        path.name: path.read_bytes() for path in second.iterdir()
    }
    assert (
        load_reconstruction_playback_package(
            report_dir=first, contract=contract, fixture=fixture
        )
        == read_model
    )


def test_loader_rejects_digest_tamper(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    report_dir = tmp_path / "package"
    write_reconstruction_playback_package(
        repo_root=REPO_ROOT,
        output_dir=report_dir,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )
    path = report_dir / "reconstruction_playback_read_model.json"
    payload = load_json_object(path)
    payload["live_acquisition_authorized"] = True
    write_json_object(path, payload)

    with pytest.raises(ValueError, match="digest mismatch"):
        load_reconstruction_playback_package(
            report_dir=report_dir, contract=contract, fixture=fixture
        )


def test_loader_rejects_extra_file_and_stale_receipt(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    report_dir = tmp_path / "package"
    write_reconstruction_playback_package(
        repo_root=REPO_ROOT,
        output_dir=report_dir,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )
    (report_dir / "undeclared.txt").write_text("undeclared")
    with pytest.raises(ValueError, match="file set mismatch"):
        load_reconstruction_playback_package(
            report_dir=report_dir, contract=contract, fixture=fixture
        )
    (report_dir / "undeclared.txt").unlink()
    validation_path = report_dir / "validation.json"
    receipt = load_json_object(validation_path)
    receipt["created_at"] = "stale"
    write_json_object(validation_path, receipt)
    manifest_path = report_dir / "manifest.json"
    manifest = load_json_object(manifest_path)
    for entry in manifest["files"]:
        if entry["path"] == "validation.json":
            entry["sha256"] = hashlib.sha256(validation_path.read_bytes()).hexdigest()
    write_json_object(manifest_path, manifest)
    with pytest.raises(ValueError, match="receipt is stale"):
        load_reconstruction_playback_package(
            report_dir=report_dir, contract=contract, fixture=fixture
        )


def test_writer_rejects_repo_and_nonempty_destinations(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    with pytest.raises(RuntimeError, match="inside repo"):
        write_reconstruction_playback_package(
            repo_root=REPO_ROOT,
            output_dir=REPO_ROOT / "generated-reconstruction-playback",
            read_model=read_model,
            contract=contract,
            fixture=fixture,
        )
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "keep").write_text("keep")
    with pytest.raises(ValueError, match="absent or empty"):
        write_reconstruction_playback_package(
            repo_root=REPO_ROOT,
            output_dir=nonempty,
            read_model=read_model,
            contract=contract,
            fixture=fixture,
        )
