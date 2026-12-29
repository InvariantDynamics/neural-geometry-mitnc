from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_PATH,
    ELIGIBLE_OOD_FEATURE_IDS,
    EXCLUDED_OOD_FEATURE_IDS,
    FAILURE_REVIEW_PATH,
    SUCCESSOR_SPLIT_ROLES,
    _sha256_file,
    build_stage2g_v3_successor_contract,
    main,
    validate_stage2g_v3_successor_contract,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION_PATH = REPO_ROOT / (
    "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json"
)
REDESIGN_PATH = REPO_ROOT / (
    "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json"
)
GENERATOR_PATH = REPO_ROOT / (
    "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json"
)
ANALYSIS_PATH = REPO_ROOT / (
    "protocols/measurement_contracts/"
    "known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json"
)


@pytest.fixture(scope="module")
def inputs() -> tuple[dict, dict, dict, dict, str, str, dict]:
    preregistration = load_json_object(PREREGISTRATION_PATH)
    redesign = load_json_object(REDESIGN_PATH)
    generator = load_json_object(GENERATOR_PATH)
    analysis = load_json_object(ANALYSIS_PATH)
    review_path = REPO_ROOT / FAILURE_REVIEW_PATH
    review_text = review_path.read_text(encoding="utf-8")
    review_sha = _sha256_file(review_path)
    payload = load_json_object(REPO_ROOT / CONTRACT_PATH)
    return (
        preregistration,
        redesign,
        generator,
        analysis,
        review_text,
        review_sha,
        payload,
    )


def _validate(payload: dict, inputs: tuple[dict, dict, dict, dict, str, str, dict]) -> dict:
    preregistration, redesign, generator, analysis, review_text, review_sha, _ = (
        inputs
    )
    return validate_stage2g_v3_successor_contract(
        payload,
        preregistration=preregistration,
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
        failure_review_text=review_text,
        failure_review_sha256=review_sha,
    )


def test_successor_contract_matches_frozen_builder_and_digest(
    inputs: tuple[dict, dict, dict, dict, str, str, dict],
) -> None:
    preregistration, redesign, generator, analysis, review_text, review_sha, payload = (
        inputs
    )
    rebuilt = build_stage2g_v3_successor_contract(
        preregistration=preregistration,
        redesign_spec=redesign,
        generator_spec=generator,
        analysis_spec=analysis,
        failure_review_text=review_text,
        failure_review_sha256=review_sha,
    )
    assert payload == rebuilt
    assert canonical_json_sha256(payload) == CONTRACT_CANONICAL_SHA256
    validation = _validate(payload, inputs)
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["fresh_support_generated"] is False
    assert validation["development_execution_authorized"] is False
    assert validation["held_out_access_authorized"] is False
    assert validation["model_inference_authorized"] is False


def test_successor_contract_freezes_common_positive_mad_feature_space(
    inputs: tuple[dict, dict, dict, dict, str, str, dict],
) -> None:
    *_, payload = inputs
    ood = payload["successor_OOD_contract"]
    assert ood["eligible_feature_ids"] == list(ELIGIBLE_OOD_FEATURE_IDS)
    assert ood["excluded_feature_ids"] == list(EXCLUDED_OOD_FEATURE_IDS)
    assert ood["common_feature_space_required_across_candidates"] is True
    assert ood["numeric_epsilon_or_floor"] == "forbidden"
    assert ood["post_support_feature_exclusion"] == "forbidden"
    assert ood["topology_and_edge_endpoints_unchanged"] is True
    gate = payload["nonreserved_end_to_end_gate"]
    assert gate["reference_support_count_per_candidate"] == 252
    assert gate["out_of_library_count_per_candidate"] == 12
    assert gate["candidate_count"] == 6
    assert gate["all_candidates_fit_and_score"] is True
    assert all(
        receipt["minimum_eligible_feature_MAD"] > 0.0
        and receipt["reference_fit_completed"] is True
        and receipt["out_of_library_scoring_completed"] is True
        for receipt in gate["candidate_receipts"]
    )
    assert gate["reserved_support_generated"] is False
    assert gate["reserved_support_read"] is False


def test_successor_contract_reserves_fresh_roles_without_authority(
    inputs: tuple[dict, dict, dict, dict, str, str, dict],
) -> None:
    preregistration, redesign, *_, payload = inputs
    reservations = payload["fresh_split_reservations"]
    assert set(reservations) == set(SUCCESSOR_SPLIT_ROLES)

    prior_seeds: set[int] = set()
    for source in (
        preregistration["split_contracts"],
        redesign["fresh_split_reservations"],
    ):
        for contract in source.values():
            for seed_range in contract["seed_namespaces"].values():
                prior_seeds.update(range(seed_range["first"], seed_range["last"] + 1))
    successor_seeds: set[int] = set()
    for contract in reservations.values():
        assert contract["reservation_only"] is True
        assert contract["support_generation_authorized"] is False
        for seed_range in contract["seed_namespaces"].values():
            values = set(range(seed_range["first"], seed_range["last"] + 1))
            assert not successor_seeds.intersection(values)
            successor_seeds.update(values)
    assert not prior_seeds.intersection(successor_seeds)
    assert all(
        value is False
        for key, value in payload["execution_boundary"].items()
        if key != "contract_only"
    )


def test_successor_contract_rejects_feature_authority_seed_and_result_mutation(
    inputs: tuple[dict, dict, dict, dict, str, str, dict],
) -> None:
    *_, payload = inputs
    tampered = deepcopy(payload)
    tampered["successor_OOD_contract"]["numeric_epsilon_or_floor"] = 1e-6
    tampered["execution_boundary"]["development_execution_authorized"] = True
    tampered["fresh_split_reservations"]["V3_SUCCESSOR_DEVELOPMENT"][
        "seed_namespaces"
    ]["latent_generation"] = {"first": 61001, "last": 61016, "count": 16}
    tampered["fresh_split_reservations"]["V3_SUCCESSOR_DEVELOPMENT"][
        "seed_namespaces"
    ]["observation_noise"] = {"first": 995001, "last": 995016, "count": 16}
    tampered["development_result"] = {"selected_OOD_cutoff": 1.0}
    validation = _validate(tampered, inputs)
    assert validation["valid"] is False
    assert "successor_OOD_feature_contract_mismatch" in validation["errors"]
    assert (
        "successor_execution_boundary_mismatch:development_execution_authorized"
        in validation["errors"]
    )
    assert "successor_seed_namespace_not_fresh" in validation["errors"]
    assert "successor_seed_namespace_overlaps_nonreserved_sentinels" in validation[
        "errors"
    ]
    assert "successor_contract_contains_result_or_payload_fields" in validation[
        "errors"
    ]


def test_successor_builder_rejects_upstream_or_review_drift(
    inputs: tuple[dict, dict, dict, dict, str, str, dict],
) -> None:
    preregistration, redesign, generator, analysis, review_text, review_sha, _ = inputs
    drifted = deepcopy(analysis)
    drifted["analysis_spec_id"] = "changed"
    with pytest.raises(ValueError, match="frozen Stage 2G v2 analysis"):
        build_stage2g_v3_successor_contract(
            preregistration=preregistration,
            redesign_spec=redesign,
            generator_spec=generator,
            analysis_spec=drifted,
            failure_review_text=review_text,
            failure_review_sha256=review_sha,
        )
    with pytest.raises(ValueError, match="exact operational failure review"):
        build_stage2g_v3_successor_contract(
            preregistration=preregistration,
            redesign_spec=redesign,
            generator_spec=generator,
            analysis_spec=analysis,
            failure_review_text=review_text,
            failure_review_sha256="0" * 64,
        )


def test_successor_cli_is_payload_free(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])
    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"fresh_support_generated": false' in output
    assert '"reserved_support_read": false' in output
    assert '"development_execution_authorized": false' in output
    assert '"held_out_access_authorized": false' in output
    assert '"model_inference_authorized": false' in output
    assert CONTRACT_CANONICAL_SHA256 in output
