from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry import known_geometry_stage2g_generator as stage2g_generator
from neural_geometry.known_geometry_stage2g_generator import (
    ALL_FRAME_TRANSFORMS,
    GENERATOR_CLAIM_CLASSIFICATION,
    GENERATOR_EVIDENCE_CLASS,
    GENERATOR_SCHEMA_VERSION,
    GENERATOR_SPEC_CANONICAL_SHA256,
    GENERATOR_SPEC_ID,
    OUT_OF_LIBRARY_FAMILY,
    SENTINEL_SEEDS,
    build_stage2g_generator_spec,
    generate_reserved_bundle,
    generate_sentinel_bundle,
    main,
    observer_adapter_input,
    reserved_case_seed_map,
    reserved_observer_adapter_input,
    validate_stage2g_generator_spec,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json"
)
GENERATOR_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json"
)


def _inputs() -> tuple[dict, dict]:
    return load_json_object(PREREGISTRATION_PATH), load_json_object(GENERATOR_PATH)


def test_committed_generator_spec_matches_builder_and_frozen_digest() -> None:
    preregistration, payload = _inputs()
    expected = build_stage2g_generator_spec(preregistration)
    validation = validate_stage2g_generator_spec(
        payload, preregistration=preregistration
    )

    assert payload == expected
    assert payload["schema_version"] == GENERATOR_SCHEMA_VERSION
    assert payload["generator_spec_id"] == GENERATOR_SPEC_ID
    assert payload["evidence_class"] == GENERATOR_EVIDENCE_CLASS
    assert payload["claim_classification"] == GENERATOR_CLAIM_CLASSIFICATION
    assert canonical_json_sha256(payload) == GENERATOR_SPEC_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []


def test_generator_freezes_full_workload_without_consuming_reserved_support() -> None:
    _, payload = _inputs()
    workload = payload["reserved_workload"]
    boundary = payload["runtime_boundary"]

    assert workload["frame_transform_ids"] == list(ALL_FRAME_TRANSFORMS)
    assert workload["observer_frame_case_count"] == 18432
    assert workload["no_geometry_control_case_count"] == 2304
    assert workload["total_case_count"] == 20736
    assert payload["sentinel_software_validation"]["sentinel_case_count"] == 324
    assert payload["sentinel_software_validation"]["reserved_seed_intersection_count"] == 0
    assert boundary["reserved_support_generated"] is False
    assert boundary["reserved_seed_values_consumed"] is False
    assert boundary["validation_entrypoint_exposes_reserved_generation"] is False


def test_sentinel_generation_is_deterministic_and_seed_sensitive() -> None:
    preregistration, _ = _inputs()
    first = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_tree",
        frame_transform_id="seeded_gaussian_random_projection",
        noise_amplitude=0.015,
        missing_point_count=2,
    )
    repeated = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_tree",
        frame_transform_id="seeded_gaussian_random_projection",
        noise_amplitude=0.015,
        missing_point_count=2,
    )
    changed_seeds = {key: value + 1000 for key, value in SENTINEL_SEEDS.items()}
    changed = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_tree",
        frame_transform_id="seeded_gaussian_random_projection",
        noise_amplitude=0.015,
        missing_point_count=2,
        seeds=changed_seeds,
    )

    assert first == repeated
    assert canonical_json_sha256(first) == canonical_json_sha256(repeated)
    assert canonical_json_sha256(first) != canonical_json_sha256(changed)


@pytest.mark.parametrize("noise_amplitude", [0.0, 0.0075, 0.015, 0.03])
@pytest.mark.parametrize("missing_point_count", [0, 2, 4])
def test_coordinate_permutation_exactly_preserves_observer_distances(
    noise_amplitude: float, missing_point_count: int
) -> None:
    preregistration, _ = _inputs()
    identity = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_cycle",
        frame_transform_id="identity",
        noise_amplitude=noise_amplitude,
        missing_point_count=missing_point_count,
    )
    permuted = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_cycle",
        frame_transform_id="coordinate_permutation",
        noise_amplitude=noise_amplitude,
        missing_point_count=missing_point_count,
    )

    assert identity["observed_frame"]["present_mask"] == permuted["observed_frame"]["present_mask"]
    assert identity["observed_frame"]["observer_distances"] == permuted["observed_frame"]["observer_distances"]


def test_out_of_library_and_no_geometry_decisions_precede_or_block_metrics() -> None:
    preregistration, _ = _inputs()
    out_of_library = generate_sentinel_bundle(
        preregistration,
        family_id=OUT_OF_LIBRARY_FAMILY,
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )
    no_geometry = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_line",
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
        no_geometry_control=True,
    )

    assert out_of_library["pre_metric_decision"] == "ABSTAIN"
    assert no_geometry["pre_metric_decision"] == "REJECT"
    assert no_geometry["control_id"] == "seeded_distance_permutation"


@pytest.mark.parametrize(
    "frame_transform_id",
    ["edge_rewiring", "degree_preserving_rewiring", "collapse_to_point"],
)
def test_observation_noise_has_semantic_effect_on_destructive_frames(
    frame_transform_id: str,
) -> None:
    preregistration, _ = _inputs()
    clean = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_tree",
        frame_transform_id=frame_transform_id,
        noise_amplitude=0.0,
        missing_point_count=0,
    )
    noisy = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_tree",
        frame_transform_id=frame_transform_id,
        noise_amplitude=0.03,
        missing_point_count=0,
    )

    assert clean["observed_frame"]["observer_distances"] != noisy["observed_frame"]["observer_distances"]


def test_degree_preserving_rewire_changes_edges_but_retains_degree_sequence() -> None:
    preregistration, _ = _inputs()
    identity = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_tree",
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )
    rewired = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_tree",
        frame_transform_id="degree_preserving_rewiring",
        noise_amplitude=0.0,
        missing_point_count=0,
    )

    original_edges = identity["observed_frame"]["observer_graph_edges"]
    rewired_edges = rewired["observed_frame"]["observer_graph_edges"]

    def degrees(edges: list[list[int]]) -> list[int]:
        values = [0] * 16
        for left, right in edges:
            values[left] += 1
            values[right] += 1
        return sorted(values)

    assert original_edges != rewired_edges
    assert degrees(original_edges) == degrees(rewired_edges)


def test_observer_adapter_firewall_exposes_only_observed_frame() -> None:
    preregistration, _ = _inputs()
    bundle = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_line",
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )

    adapter = observer_adapter_input(bundle)

    assert set(adapter) == {"observed_frame"}
    assert "latent_truth" not in str(adapter)
    assert "family_id" not in str(adapter)
    assert "seeds" not in str(adapter)


def test_generator_rejects_reserved_seeds_before_fixture_generation() -> None:
    preregistration, _ = _inputs()
    reserved = {
        namespace: preregistration["split_contracts"]["METRIC_TRAINING"]["seed_namespaces"][namespace]["first"]
        for namespace in SENTINEL_SEEDS
    }

    with pytest.raises(ValueError, match="nonreserved seeds"):
        generate_sentinel_bundle(
            preregistration,
            family_id="stochastic_line",
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=0,
            seeds=reserved,
        )


def test_reserved_seed_map_is_exact_and_disjoint_across_split_roles() -> None:
    preregistration, _ = _inputs()
    role_seed_sets: dict[str, set[int]] = {}

    for split_role, split in preregistration["split_contracts"].items():
        first_index = split["cluster_index_range"]["first"]
        last_index = split["cluster_index_range"]["last"]
        first = reserved_case_seed_map(
            preregistration,
            split_role=split_role,
            cluster_index=first_index,
        )
        last = reserved_case_seed_map(
            preregistration,
            split_role=split_role,
            cluster_index=last_index,
        )

        assert first == {
            namespace: bounds["first"]
            for namespace, bounds in split["seed_namespaces"].items()
        }
        assert last == {
            namespace: bounds["last"]
            for namespace, bounds in split["seed_namespaces"].items()
        }
        role_seed_sets[split_role] = {
            seed
            for cluster_index in range(first_index, last_index + 1)
            for seed in reserved_case_seed_map(
                preregistration,
                split_role=split_role,
                cluster_index=cluster_index,
            ).values()
        }

    for role, seeds in role_seed_sets.items():
        assert all(seeds.isdisjoint(other) for other_role, other in role_seed_sets.items() if other_role != role)


def test_reserved_generation_authorization_precedes_seed_derivation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preregistration, _ = _inputs()

    def forbidden_seed_derivation(*args: object, **kwargs: object) -> dict:
        raise AssertionError("seed derivation must not be reached")

    monkeypatch.setattr(
        stage2g_generator, "reserved_case_seed_map", forbidden_seed_derivation
    )

    with pytest.raises(ValueError, match="requires explicit execution authorization"):
        generate_reserved_bundle(
            preregistration,
            split_role="METRIC_TRAINING",
            cluster_index=0,
            family_id="stochastic_line",
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=0,
            authorize_reserved_generation=False,
        )


@pytest.mark.parametrize("split_role", ["PRIMARY_EVALUATION", "REPLICATION"])
def test_reserved_generation_interface_blocks_heldout_roles(split_role: str) -> None:
    preregistration, _ = _inputs()

    with pytest.raises(ValueError, match="cannot access primary or replication"):
        generate_reserved_bundle(
            preregistration,
            split_role=split_role,
            cluster_index=0,
            family_id="stochastic_line",
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=0,
            authorize_reserved_generation=True,
        )


def test_reserved_observer_adapter_requires_execution_authority() -> None:
    preregistration, _ = _inputs()
    sentinel = generate_sentinel_bundle(
        preregistration,
        family_id="stochastic_line",
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )

    with pytest.raises(ValueError, match="requires explicit execution authorization"):
        reserved_observer_adapter_input(
            sentinel, authorize_reserved_generation=False
        )


def test_generator_validator_rejects_payload_result_or_authority_tampering() -> None:
    preregistration, payload = _inputs()
    tampered = deepcopy(payload)
    tampered["metric_value"] = 0.5
    tampered["runtime_boundary"]["reserved_support_generated"] = True
    tampered["runtime_boundary"][
        "future_reserved_execution_requires_separate_guarded_runner_and_explicit_authorization"
    ] = False

    validation = validate_stage2g_generator_spec(
        tampered, preregistration=preregistration
    )

    assert validation["valid"] is False
    assert "stage2g_generator_spec_contains_payload_result_or_model_fields" in validation["errors"]
    assert "stage2g_generator_runtime_boundary_must_remain_payload_free" in validation["errors"]
    assert "stage2g_generator_future_execution_guard_missing" in validation["errors"]
    assert "stage2g_generator_spec_does_not_match_frozen_builder" in validation["errors"]


def test_generator_cli_validates_without_reserved_generation(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"reserved_support_generated": false' in output
    assert GENERATOR_SPEC_CANONICAL_SHA256 in output
