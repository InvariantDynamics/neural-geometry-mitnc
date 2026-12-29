from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_preregistration import SEED_NAMESPACES
from neural_geometry.known_geometry_stage2g_v2_generator import (
    FRAME_TRANSFORMS,
    RECOGNITION_FAMILIES,
    SENTINEL_SEEDS,
    V2_GENERATOR_SPEC_CANONICAL_SHA256,
    V2_GENERATOR_SPEC_PATH,
    build_stage2g_v2_generator_spec,
    generate_v2_sentinel_bundle,
    main,
    observer_adapter_input,
    reserved_case_seed_map,
    validate_stage2g_v2_generator_spec,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_PATH,
    V2_SPLIT_ROLES,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict]:
    return (
        load_json_object(REPO_ROOT / STAGE2G_V2_REDESIGN_SPEC_PATH),
        load_json_object(REPO_ROOT / V2_GENERATOR_SPEC_PATH),
    )


def _validate(payload: dict, *, redesign: dict | None = None) -> dict:
    canonical_redesign, _ = _inputs()
    return validate_stage2g_v2_generator_spec(
        payload, redesign_spec=redesign or canonical_redesign
    )


def test_v2_generator_matches_frozen_builder_and_digest() -> None:
    redesign, payload = _inputs()
    rebuilt = build_stage2g_v2_generator_spec(redesign)
    validation = _validate(payload)

    assert payload == rebuilt
    assert canonical_json_sha256(payload) == V2_GENERATOR_SPEC_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["reserved_support_generated"] is False
    assert validation["held_out_support_read"] is False
    assert validation["model_inference_used"] is False


def test_v2_generator_freezes_workload_without_consuming_support() -> None:
    _, payload = _inputs()
    workload = payload["reserved_workload_contract"]
    sentinel = payload["sentinel_software_validation"]

    assert workload["role_ids"] == list(V2_SPLIT_ROLES)
    assert workload["observer_frame_case_count_per_role"] == 3456
    assert workload["no_geometry_case_count_per_role"] == 576
    assert workload["out_of_library_case_count_per_role"] == 192
    assert workload["total_reserved_case_count"] == 21120
    assert sentinel["sentinel_case_count"] == 264
    assert sentinel["reserved_seed_intersection_count"] == 0
    assert sentinel["clean_identifiability_failure_count"] == 0
    assert payload["runtime_boundary"]["reserved_generation_entrypoint_exposed"] is False


def test_v2_sentinel_is_deterministic_and_seed_sensitive() -> None:
    redesign, _ = _inputs()
    first = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_tree",
        frame_transform_id="seeded_gaussian_random_projection",
        noise_amplitude=0.015,
        missing_point_count=2,
    )
    repeated = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_tree",
        frame_transform_id="seeded_gaussian_random_projection",
        noise_amplitude=0.015,
        missing_point_count=2,
    )
    changed = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_tree",
        frame_transform_id="seeded_gaussian_random_projection",
        noise_amplitude=0.015,
        missing_point_count=2,
        seeds={key: value + 1000 for key, value in SENTINEL_SEEDS.items()},
    )

    assert first == repeated
    assert canonical_json_sha256(first) != canonical_json_sha256(changed)


@pytest.mark.parametrize("noise", [0.0, 0.0075, 0.015, 0.03])
@pytest.mark.parametrize("missing", [0, 2, 4])
def test_coordinate_permutation_preserves_distance_and_topology_channels(
    noise: float, missing: int
) -> None:
    redesign, _ = _inputs()
    identity = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_cycle",
        frame_transform_id="identity",
        noise_amplitude=noise,
        missing_point_count=missing,
    )
    permuted = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_cycle",
        frame_transform_id="coordinate_permutation",
        noise_amplitude=noise,
        missing_point_count=missing,
    )

    assert identity["observer_frame"] == permuted["observer_frame"]


def test_observer_firewall_exposes_two_channels_without_truth_or_routing() -> None:
    redesign, _ = _inputs()
    bundle = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_line",
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )
    adapter = observer_adapter_input(bundle)

    assert set(adapter) == {"observer_frame"}
    assert set(adapter["observer_frame"]) == {
        "schema_version",
        "point_count",
        "present_mask",
        "distance_channel",
        "topology_channel",
    }
    assert "family_id" not in str(adapter)
    assert "graph_edges" not in str(adapter)
    assert "seeds" not in str(adapter)


@pytest.mark.parametrize("family_id", RECOGNITION_FAMILIES)
def test_degree_preserving_rewire_changes_edges_but_not_degrees(family_id: str) -> None:
    redesign, _ = _inputs()
    identity = generate_v2_sentinel_bundle(
        redesign,
        family_id=family_id,
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )
    rewired = generate_v2_sentinel_bundle(
        redesign,
        family_id=family_id,
        frame_transform_id="degree_preserving_rewiring",
        noise_amplitude=0.0,
        missing_point_count=0,
    )

    def degrees(edges: list[list[int]]) -> list[int]:
        result = [0] * 16
        for left, right in edges:
            result[left] += 1
            result[right] += 1
        return sorted(result)

    reference = identity["audit_target"]["observed_graph_edges"]
    changed = rewired["audit_target"]["observed_graph_edges"]
    assert reference != changed
    assert degrees(reference) == degrees(changed)


def test_missingness_and_OOD_decisions_are_not_silent_or_family_routed() -> None:
    redesign, _ = _inputs()
    partial = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_tree",
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=2,
    )
    ool = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_grid_out_of_recognition_library",
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )

    assert partial["pre_metric_decisions"]["topology"] == (
        "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION"
    )
    assert partial["pre_metric_decisions"]["distance"] == "SCORE"
    assert ool["pre_metric_decisions"]["out_of_library"] == (
        "OBSERVER_DERIVED_DECISION_REQUIRED"
    )


def test_sentinel_rejects_reserved_seed_values() -> None:
    redesign, _ = _inputs()
    reserved = {
        namespace: redesign["fresh_split_reservations"]["METRIC_TRAINING"][
            "seed_namespaces"
        ][namespace]["first"]
        for namespace in SEED_NAMESPACES
    }
    with pytest.raises(ValueError, match="nonreserved seeds"):
        generate_v2_sentinel_bundle(
            redesign,
            family_id="stochastic_line",
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=0,
            seeds=reserved,
        )


def test_reserved_seed_map_exactly_uses_each_fresh_role_reservation() -> None:
    redesign, _ = _inputs()
    all_values: set[int] = set()
    for role in V2_SPLIT_ROLES:
        first = reserved_case_seed_map(redesign, split_role=role, cluster_index=0)
        last = reserved_case_seed_map(redesign, split_role=role, cluster_index=15)
        assert first == {
            namespace: bounds["first"]
            for namespace, bounds in redesign["fresh_split_reservations"][role][
                "seed_namespaces"
            ].items()
        }
        assert last == {
            namespace: bounds["last"]
            for namespace, bounds in redesign["fresh_split_reservations"][role][
                "seed_namespaces"
            ].items()
        }
        role_values = {
            value
            for cluster_index in range(16)
            for value in reserved_case_seed_map(
                redesign, split_role=role, cluster_index=cluster_index
            ).values()
        }
        assert not role_values.intersection(all_values)
        all_values.update(role_values)


def test_v2_generator_validator_rejects_payload_firewall_and_authority_tampering() -> None:
    _, payload = _inputs()
    tampered = deepcopy(payload)
    tampered["metric_value"] = 0.5
    tampered["observer_representation_contract"][
        "family_truth_or_audit_edges_available_to_observer"
    ] = True
    tampered["runtime_boundary"]["reserved_support_generated"] = True
    tampered["runtime_boundary"][
        "future_reserved_generation_requires_separate_guarded_runner"
    ] = False

    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "stage2g_v2_generator_contains_payload_result_or_model_fields" in validation[
        "errors"
    ]
    assert "stage2g_v2_generator_observer_firewall_mismatch" in validation["errors"]
    assert "stage2g_v2_generator_runtime_boundary_mismatch" in validation["errors"]
    assert "stage2g_v2_generator_future_runner_guard_missing" in validation["errors"]


def test_v2_generator_cli_validates_without_generation(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"reserved_support_generated": false' in output
    assert '"held_out_support_read": false' in output
    assert V2_GENERATOR_SPEC_CANONICAL_SHA256 in output
