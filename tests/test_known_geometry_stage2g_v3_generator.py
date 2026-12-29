from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_v2_generator import (
    PROHIBITED_OBSERVER_FIELDS,
    V2_GENERATOR_SPEC_PATH,
    observer_adapter_input,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_generator import (
    V3_GENERATOR_SPEC_CANONICAL_SHA256,
    V3_GENERATOR_SPEC_PATH,
    V3_OBSERVER_FRAME_SCHEMA_VERSION,
    V3_SENTINEL_BUNDLE_SCHEMA_VERSION,
    build_stage2g_v3_generator_spec,
    generate_v3_sentinel_bundle,
    main,
    reserved_case_seed_map,
    validate_stage2g_v3_generator_spec,
)
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    CONTRACT_PATH,
    SUCCESSOR_SPLIT_ROLES,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, dict, dict]:
    return (
        load_json_object(REPO_ROOT / CONTRACT_PATH),
        load_json_object(REPO_ROOT / STAGE2G_V2_REDESIGN_SPEC_PATH),
        load_json_object(REPO_ROOT / V2_GENERATOR_SPEC_PATH),
        load_json_object(REPO_ROOT / V3_GENERATOR_SPEC_PATH),
    )


def _validate(payload: dict, *, successor: dict | None = None) -> dict:
    canonical_successor, redesign, v2_generator, _ = _inputs()
    return validate_stage2g_v3_generator_spec(
        payload,
        successor_contract=successor or canonical_successor,
        redesign_spec=redesign,
        v2_generator_spec=v2_generator,
    )


def test_v3_generator_matches_frozen_builder_and_digest() -> None:
    successor, redesign, v2_generator, payload = _inputs()

    rebuilt = build_stage2g_v3_generator_spec(
        successor_contract=successor,
        redesign_spec=redesign,
        v2_generator_spec=v2_generator,
    )
    validation = _validate(payload)

    assert payload == rebuilt
    assert canonical_json_sha256(payload) == V3_GENERATOR_SPEC_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["reserved_support_generated"] is False
    assert validation["next_authorized_artifact"] == (
        "payload_free_stage2g_v3_premeasurement_analysis_specification"
    )


def test_v3_sentinel_is_deterministic_versioned_and_observer_separated() -> None:
    successor, redesign, _, _ = _inputs()
    first = generate_v3_sentinel_bundle(
        successor,
        redesign,
        family_id="stochastic_tree",
        frame_transform_id="degree_preserving_rewiring",
        noise_amplitude=0.015,
        missing_point_count=2,
    )
    second = generate_v3_sentinel_bundle(
        successor,
        redesign,
        family_id="stochastic_tree",
        frame_transform_id="degree_preserving_rewiring",
        noise_amplitude=0.015,
        missing_point_count=2,
    )

    assert first == second
    assert first["schema_version"] == V3_SENTINEL_BUNDLE_SCHEMA_VERSION
    assert first["observer_frame"]["schema_version"] == (
        V3_OBSERVER_FRAME_SCHEMA_VERSION
    )
    adapter = observer_adapter_input(first)
    assert set(adapter) == {"observer_frame"}
    assert not PROHIBITED_OBSERVER_FIELDS.intersection(adapter["observer_frame"])


@pytest.mark.parametrize("split_role", SUCCESSOR_SPLIT_ROLES)
def test_v3_reserved_seed_map_uses_exact_fresh_role_ranges(split_role: str) -> None:
    successor, _, _, _ = _inputs()
    first = reserved_case_seed_map(
        successor, split_role=split_role, cluster_index=0
    )
    last = reserved_case_seed_map(
        successor, split_role=split_role, cluster_index=15
    )
    reservation = successor["fresh_split_reservations"][split_role]

    assert first == {
        namespace: contract["first"]
        for namespace, contract in reservation["seed_namespaces"].items()
    }
    assert last == {
        namespace: contract["last"]
        for namespace, contract in reservation["seed_namespaces"].items()
    }


def test_v3_sentinel_rejects_reserved_successor_seeds() -> None:
    successor, redesign, _, _ = _inputs()
    seeds = reserved_case_seed_map(
        successor, split_role="V3_SUCCESSOR_DEVELOPMENT", cluster_index=0
    )

    with pytest.raises(ValueError, match="reserved Stage 2G v3 seed"):
        generate_v3_sentinel_bundle(
            successor,
            redesign,
            family_id="stochastic_line",
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=0,
            seeds=seeds,
        )


def test_v3_generator_validator_rejects_authority_payload_and_upstream_tampering() -> None:
    successor, _, _, payload = _inputs()
    tampered_payload = deepcopy(payload)
    tampered_payload["runtime_boundary"]["reserved_support_generated"] = True
    tampered_payload["case_rows"] = []
    payload_validation = _validate(tampered_payload)

    tampered_successor = deepcopy(successor)
    tampered_successor["execution_boundary"]["support_generation_authorized"] = True
    upstream_validation = _validate(payload, successor=tampered_successor)

    assert payload_validation["valid"] is False
    assert "stage2g_v3_generator_contains_payload_result_or_model_fields" in (
        payload_validation["errors"]
    )
    assert "stage2g_v3_generator_runtime_boundary_mismatch" in (
        payload_validation["errors"]
    )
    assert upstream_validation["valid"] is False
    assert "upstream_or_sentinel_validation_error:ValueError" in (
        upstream_validation["errors"]
    )


def test_v3_generator_cli_validates_without_generation_authority(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"reserved_support_generated": false' in output
