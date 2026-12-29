from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256
from neural_geometry.formal_metrics import (
    build_formal_metric_protocol,
    build_formal_sno_metrics,
    formal_calibration_scale,
    formal_guidance_discordance,
    formal_local_geodesic_distortion,
    formal_projection_shadow,
    validate_formal_metric_protocol,
    validate_formal_sno_metrics,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "protocols/metric_contracts/sno_formal_metrics_v1.json"
REFERENCE_PATH = REPO_ROOT / "tests/fixtures/formal_metrics/valid_reference_v1.json"
REFERENCE_TOPOLOGY_RESULT_SHA256 = canonical_json_sha256(
    {
        "adapter_id": "deterministic_reference_topology_adapter",
        "result_id": "deterministic_reference_topology_result_v1",
        "topology_preserved": True,
    }
)


def observer_frame() -> dict[str, str]:
    return {
        "system": "deterministic_formal_metric_reference",
        "state": "synthetic_distance_and_guidance_summary",
        "projection": "identity",
        "intrinsic_distance_metric": "reference_intrinsic_metric",
        "intrinsic_distance_unit": "unitless",
        "frame_distance_metric": "reference_frame_metric",
        "frame_distance_unit": "unitless",
        "guidance_coordinate_frame": "oriented_unitless_cartesian_2d",
    }


def build_reference(**overrides: object) -> dict[str, object]:
    arguments: dict[str, object] = {
        "expected_distances": [1.0, 2.0, 3.0],
        "observed_distances": [1.0, 2.0, 3.0],
        "evaluation_pair_ids": ["pair_0", "pair_1", "pair_2"],
        "evaluation_support_id": "reference_evaluation_support_v1",
        "observer_frame": observer_frame(),
        "scale_policy": "commensurate_units",
        "scale_calibration_id": "commensurate_units_no_calibration",
        "calibration_pair_ids": [],
        "calibration_expected_distances": [],
        "calibration_observed_distances": [],
        "coverage_observed_support": 3.0,
        "coverage_declared_support": 3.0,
        "coverage_method": "complete_declared_synthetic_support",
        "coverage_support_id": "reference_coverage_support_v1",
        "stability_observed_distance_sets": [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        "stability_frame_ids": ["base", "declared_identity_perturbation"],
        "stability_manifest_id": "reference_stability_frames_v1",
        "topology_preserved": True,
        "topology_adapter_id": "deterministic_reference_topology_adapter",
        "topology_result_id": "deterministic_reference_topology_result_v1",
        "topology_result_sha256": REFERENCE_TOPOLOGY_RESULT_SHA256,
        "local_radius": 2.0,
        "guidance_vectors": [[1.0, 0.0], [2.0, 0.0]],
        "guidance_source_ids": ["reference_gradient", "reference_tangent_fit"],
        "guidance_manifest_id": "reference_guidance_sources_v1",
        "guidance_orientation_rule": "positive_x_axis_is_forward",
    }
    arguments.update(overrides)
    return build_formal_sno_metrics(**arguments)  # type: ignore[arg-type,return-value]


def test_frozen_formal_metric_protocol_validates() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text())

    validation = validate_formal_metric_protocol(protocol)

    assert protocol == build_formal_metric_protocol()
    assert validation["valid"] is True

    type_confused = copy.deepcopy(protocol)
    type_confused["scientific_claim_ready"] = 0
    assert validate_formal_metric_protocol(type_confused)["valid"] is False


def test_formal_reference_has_exact_preserving_scores() -> None:
    report = build_reference()
    metrics = report["metrics"]

    assert metrics["PSE_v1"]["value"] == pytest.approx(0.0)
    assert metrics["PS_v1"]["value"] == pytest.approx(1.0)
    assert metrics["SO_v1"]["value"] == pytest.approx(1.0)
    assert metrics["LGD_v1"]["value"] == pytest.approx(0.0)
    assert metrics["LGDisc_v1"]["value"] == pytest.approx(0.0)
    assert validate_formal_sno_metrics(report, protocol=build_formal_metric_protocol())["valid"] is True


def test_projection_shadow_uses_locked_disjoint_calibration_scale() -> None:
    report = build_reference(
        expected_distances=[2.0, 4.0, 6.0],
        observed_distances=[1.0, 2.0, 3.0],
        scale_policy="disjoint_calibration_support",
        scale_calibration_id="metric_calibration_split_v1",
        calibration_pair_ids=["calibration_0", "calibration_1", "calibration_2"],
        calibration_expected_distances=[2.0, 4.0, 6.0],
        calibration_observed_distances=[1.0, 2.0, 3.0],
        local_radius=4.0,
    )

    assert report["metrics"]["PSE_v1"]["value"] == pytest.approx(0.0)
    assert report["metrics"]["PS_v1"]["value"] == pytest.approx(1.0)
    assert report["measurement_contract"]["scale_fit"] == pytest.approx(2.0)


def test_projection_shadow_clips_only_the_bounded_preservation_score() -> None:
    projection = formal_projection_shadow([1.0, 2.0], [4.0, 8.0], scale_fit=1.0)

    assert projection["pse"] > 1.0
    assert projection["normalized_pse"] == pytest.approx(1.0)
    assert projection["ps"] == pytest.approx(0.0)


def test_formal_distance_epsilon_remains_positive_for_subnormal_support() -> None:
    projection = formal_projection_shadow(
        [0.0, 5e-324, 1e-323],
        [0.0, 5e-324, 1e-323],
        scale_fit=1.0,
    )

    assert projection["epsilon"] > 0.0
    assert projection["pse"] == pytest.approx(0.0)


def test_projection_shadow_preserves_identical_maximum_finite_distances() -> None:
    maximum_finite = float.fromhex("0x1.fffffffffffffp+1023")

    projection = formal_projection_shadow(
        [maximum_finite, maximum_finite],
        [maximum_finite, maximum_finite],
        scale_fit=1.0,
    )

    assert projection["pse"] == pytest.approx(0.0)
    assert projection["ps"] == pytest.approx(1.0)


def test_calibration_scale_is_stable_for_large_finite_distances() -> None:
    assert formal_calibration_scale([1e308, 5e307], [1e308, 5e307]) == pytest.approx(1.0)


def test_formal_builder_rejects_overlapping_or_invalid_calibration_and_missingness() -> None:
    with pytest.raises(ValueError, match="must differ"):
        build_reference(
            scale_policy="disjoint_calibration_support",
            scale_calibration_id="reference_evaluation_support_v1",
            calibration_pair_ids=["calibration_0", "calibration_1", "calibration_2"],
            calibration_expected_distances=[2.0, 4.0, 6.0],
            calibration_observed_distances=[1.0, 2.0, 3.0],
        )
    with pytest.raises(ValueError, match="must be disjoint"):
        build_reference(
            scale_policy="disjoint_calibration_support",
            scale_calibration_id="metric_calibration_split_v1",
            calibration_pair_ids=["pair_0", "calibration_1", "calibration_2"],
            calibration_expected_distances=[2.0, 4.0, 6.0],
            calibration_observed_distances=[1.0, 2.0, 3.0],
        )
    with pytest.raises(ValueError, match="positive observed-distance energy"):
        formal_calibration_scale([1.0, 2.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        build_reference(observed_distances=[1.0, float("nan"), 3.0])
    with pytest.raises(ValueError, match="numeric"):
        build_reference(coverage_observed_support=True)


def test_local_geodesic_distortion_includes_zero_distance_equivalence_splits() -> None:
    report = formal_local_geodesic_distortion(
        [0.0, 1.0],
        [10.0, 1.0],
        scale_fit=1.0,
        local_radius=1.0,
    )

    assert report["local_pair_count"] == 2
    assert report["value"] > 1e12


def test_structural_observability_is_multiplicative_and_fail_closed() -> None:
    report = build_reference(
        coverage_observed_support=1.5,
        stability_observed_distance_sets=[[1.0, 2.0, 3.0], [1.4, 2.8, 4.2]],
    )

    assert report["metrics"]["SO_v1"]["value"] == pytest.approx(0.3)
    assert report["metrics"]["SO_v1"]["components"]["metric_fidelity"] == pytest.approx(1.0)
    assert report["metrics"]["SO_v1"]["components"]["coverage"] == pytest.approx(0.5)
    assert report["metrics"]["SO_v1"]["components"]["stability"] == pytest.approx(0.6)
    assert report["metrics"]["SO_v1"]["components"]["topology_preservation"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="at least one preregistered perturbation"):
        build_reference(
            stability_observed_distance_sets=[[1.0, 2.0, 3.0]],
            stability_frame_ids=["base"],
        )
    with pytest.raises(ValueError, match="undefined for constant"):
        build_reference(
            observed_distances=[1.0, 1.0, 1.0],
            stability_observed_distance_sets=[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        )
    with pytest.raises(ValueError, match="begin with the base frame"):
        build_reference(stability_frame_ids=["alternate_a", "alternate_b"])
    with pytest.raises(ValueError, match="base stability distance set must equal"):
        build_reference(stability_observed_distance_sets=[[1.1, 2.0, 3.0], [1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="0 <= observed <= declared"):
        build_reference(coverage_observed_support=4.0)


def test_structural_observability_topology_failure_saturates_but_preserves_components() -> None:
    report = build_reference(topology_preserved=False)

    assert report["metrics"]["SO_v1"]["value"] == pytest.approx(0.0)
    assert report["metrics"]["SO_v1"]["components"]["metric_fidelity"] == pytest.approx(1.0)


def test_guidance_discordance_aligned_orthogonal_opposed_and_scale_invariant() -> None:
    aligned = formal_guidance_discordance([[1.0, 0.0], [3.0, 0.0]])
    orthogonal = formal_guidance_discordance([[1.0, 0.0], [0.0, 4.0]])
    opposed = formal_guidance_discordance([[1.0, 0.0], [-2.0, 0.0]])
    aligned_large = formal_guidance_discordance([[1e308, 0.0], [1e308, 0.0]])
    aligned_small = formal_guidance_discordance([[1e-308, 0.0], [1e-308, 0.0]])

    assert aligned["value"] == pytest.approx(0.0)
    assert orthogonal["value"] == pytest.approx(0.5)
    assert opposed["value"] == pytest.approx(1.0)
    assert aligned_large["value"] == pytest.approx(0.0)
    assert aligned_small["value"] == pytest.approx(0.0)


def test_guidance_discordance_rejects_undefined_inputs() -> None:
    with pytest.raises(ValueError, match="at least two"):
        formal_guidance_discordance([[1.0, 0.0]])
    with pytest.raises(ValueError, match="shared"):
        formal_guidance_discordance([[1.0, 0.0], [1.0]])
    with pytest.raises(ValueError, match="non-zero"):
        formal_guidance_discordance([[1.0, 0.0], [0.0, 0.0]])


def test_declared_support_hashes_bind_exact_perturbation_and_guidance_membership() -> None:
    reference = build_reference()
    expanded = build_reference(
        stability_observed_distance_sets=[
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
        ],
        stability_frame_ids=["base", "declared_identity_perturbation", "declared_second_perturbation"],
        guidance_vectors=[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        guidance_source_ids=["reference_gradient", "reference_tangent_fit", "reference_third_estimator"],
    )

    assert (
        reference["measurement_contract"]["stability_support_sha256"]
        != expanded["measurement_contract"]["stability_support_sha256"]
    )
    assert (
        reference["measurement_contract"]["guidance_support_sha256"]
        != expanded["measurement_contract"]["guidance_support_sha256"]
    )
    reduced_coverage = build_reference(coverage_observed_support=2.0)
    assert (
        reference["measurement_contract"]["coverage_support_sha256"]
        != reduced_coverage["measurement_contract"]["coverage_support_sha256"]
    )


def test_formal_validator_recomputes_after_coherent_calculation_hash_tamper() -> None:
    report = copy.deepcopy(build_reference())
    report["calculation_inputs"]["local_radius"] = 1.5
    report["calculation_input_sha256"] = canonical_json_sha256(
        {
            "observer_frame": report["observer_frame"],
            "calculation_inputs": report["calculation_inputs"],
        }
    )

    validation = validate_formal_sno_metrics(report, protocol=build_formal_metric_protocol())

    assert validation["valid"] is False
    assert "report_does_not_match_recomputed_formal_metrics" in validation["errors"]


def test_formal_validator_rejects_empty_calculation_input_bypass_and_forged_metrics() -> None:
    report = copy.deepcopy(build_reference())
    report["calculation_inputs"] = {}
    report["calculation_input_sha256"] = canonical_json_sha256(
        {"observer_frame": report["observer_frame"], "calculation_inputs": {}}
    )
    report["metrics"]["PSE_v1"]["value"] = 0.5
    report["metrics"]["PS_v1"]["value"] = 0.5
    report["metrics"]["PS_v1"]["normalized_pse"] = 0.5
    report["metrics"]["SO_v1"]["stability_projection_shadow_scores"] = [0.5, 0.5]
    report["metrics"]["SO_v1"]["components"]["stability"] = 0.5
    report["metrics"]["SO_v1"]["value"] = 0.5

    validation = validate_formal_sno_metrics(report, protocol=build_formal_metric_protocol())

    assert validation["valid"] is False
    assert "invalid_calculation_input_field_coverage" in validation["errors"]
    assert "formal_metric_recomputation_failed" in validation["errors"]


def test_formal_validator_rejects_tampering_and_v0_promotion() -> None:
    report = copy.deepcopy(build_reference())
    report["metrics"]["PS_v1"]["value"] = 0.0

    validation = validate_formal_sno_metrics(report, protocol=build_formal_metric_protocol())
    v0_validation = validate_formal_sno_metrics(
        {"schema_version": "sno.canonical_metrics.v0"},
        protocol=build_formal_metric_protocol(),
    )

    assert validation["valid"] is False
    assert "PS_v1_transform_mismatch" in validation["errors"]
    assert v0_validation["valid"] is False
    assert "invalid_schema_version" in v0_validation["errors"]


def test_formal_validator_returns_structured_invalid_for_extreme_and_unhashable_json_values() -> None:
    huge_numeric = copy.deepcopy(build_reference())
    huge_numeric["metrics"]["PSE_v1"]["value"] = 10**400
    unhashable_policy = copy.deepcopy(build_reference())
    unhashable_policy["measurement_contract"]["scale_policy"] = {}
    huge_calculation_input = copy.deepcopy(build_reference())
    huge_calculation_input["calculation_inputs"]["local_radius"] = 10**400
    huge_calculation_input["calculation_input_sha256"] = canonical_json_sha256(
        {
            "observer_frame": huge_calculation_input["observer_frame"],
            "calculation_inputs": huge_calculation_input["calculation_inputs"],
        }
    )

    huge_validation = validate_formal_sno_metrics(huge_numeric, protocol=build_formal_metric_protocol())
    policy_validation = validate_formal_sno_metrics(unhashable_policy, protocol=build_formal_metric_protocol())
    calculation_validation = validate_formal_sno_metrics(
        huge_calculation_input, protocol=build_formal_metric_protocol()
    )

    assert huge_validation["valid"] is False
    assert "invalid_PSE_v1_value" in huge_validation["errors"]
    assert policy_validation["valid"] is False
    assert "invalid_scale_policy" in policy_validation["errors"]
    assert calculation_validation["valid"] is False
    assert "formal_metric_recomputation_failed" in calculation_validation["errors"]


def test_formal_units_distinguish_intrinsic_frame_and_scale_units() -> None:
    noncommensurate_frame = observer_frame()
    noncommensurate_frame["frame_distance_unit"] = "frame_pixel"
    report = build_reference(
        observer_frame=noncommensurate_frame,
        scale_policy="disjoint_calibration_support",
        scale_calibration_id="metric_calibration_split_v1",
        calibration_pair_ids=["calibration_0", "calibration_1", "calibration_2"],
        calibration_expected_distances=[2.0, 4.0, 6.0],
        calibration_observed_distances=[1.0, 2.0, 3.0],
    )

    assert report["measurement_contract"]["scale_fit_unit"] == {
        "numerator": "unitless",
        "denominator": "frame_pixel",
    }
    assert report["metrics"]["LGD_v1"]["local_radius_unit"] == "unitless"
    with pytest.raises(ValueError, match="matching intrinsic and frame distance units"):
        build_reference(observer_frame=noncommensurate_frame)


def test_formal_builder_rejects_invalid_observer_frame_and_topology_attestation_hash() -> None:
    whitespace_frame = observer_frame()
    whitespace_frame["intrinsic_distance_unit"] = " "
    extended_frame: dict[str, object] = observer_frame()
    extended_frame["unbound_nonfinite_extension"] = float("nan")

    with pytest.raises(ValueError, match="observer_frame"):
        build_reference(observer_frame=whitespace_frame)
    with pytest.raises(ValueError, match="observer_frame"):
        build_reference(observer_frame=extended_frame)
    with pytest.raises(ValueError, match="SHA-256"):
        build_reference(topology_result_sha256="not-a-sha256")


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        (
            lambda report: report["measurement_contract"].__setitem__("scale_fit", 2.0),
            "report_does_not_match_recomputed_formal_metrics",
        ),
        (
            lambda report: report["metrics"]["PSE_v1"].__setitem__("pair_count", 2),
            "PSE_v1_pair_count_mismatch",
        ),
        (
            lambda report: report["metrics"]["PSE_v1"].__setitem__("value", True),
            "invalid_PSE_v1_value",
        ),
        (
            lambda report: report["metrics"]["PS_v1"].__setitem__("normalized_pse", 0.5),
            "PS_v1_normalized_pse_mismatch",
        ),
        (
            lambda report: report["metrics"]["SO_v1"]["stability_projection_shadow_scores"].__setitem__(0, 1.5),
            "SO_v1_invalid_components",
        ),
        (
            lambda report: report["metrics"]["SO_v1"]["components"].__setitem__("topology_preservation", 0.5),
            "SO_v1_topology_component_must_be_binary",
        ),
        (
            lambda report: report["metrics"]["LGDisc_v1"].__setitem__("guidance_coordinate_frame", "other_frame"),
            "LGDisc_v1_guidance_frame_mismatch",
        ),
        (
            lambda report: report["metrics"]["LGDisc_v1"].__setitem__("guidance_source_ids", [{"bad": True}, "ok"]),
            "LGDisc_v1_invalid_guidance_sources",
        ),
        (
            lambda report: report["metrics"]["LGD_v1"].__setitem__("local_radius", 0.5),
            "report_does_not_match_recomputed_formal_metrics",
        ),
        (
            lambda report: report["calculation_inputs"].__setitem__("local_radius", 0.5),
            "calculation_input_sha256_mismatch",
        ),
        (
            lambda report: report["measurement_contract"].__setitem__(
                "calibration_evaluation_overlap_count", 1
            ),
            "calibration_evaluation_overlap_must_be_zero",
        ),
        (
            lambda report: report["measurement_contract"].__setitem__("calibration_pair_count", False),
            "report_does_not_match_recomputed_formal_metrics",
        ),
        (
            lambda report: report["measurement_contract"].__setitem__(
                "calibration_evaluation_overlap_count", False
            ),
            "report_does_not_match_recomputed_formal_metrics",
        ),
        (
            lambda report: report["metrics"]["LGDisc_v1"].__setitem__("guidance_count", 2.0),
            "report_does_not_match_recomputed_formal_metrics",
        ),
    ],
)
def test_formal_validator_fails_closed_on_contract_tampering(mutation, expected_error: str) -> None:  # type: ignore[no-untyped-def]
    report = copy.deepcopy(build_reference())
    mutation(report)

    validation = validate_formal_sno_metrics(report, protocol=build_formal_metric_protocol())

    assert validation["valid"] is False
    assert expected_error in validation["errors"]


def test_committed_reference_fixture_and_cli_validate() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text())
    report = json.loads(REFERENCE_PATH.read_text())

    assert validate_formal_sno_metrics(report, protocol=protocol)["valid"] is True
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_geometry.formal_metrics",
            "--protocol",
            str(PROTOCOL_PATH),
            "--report",
            str(REFERENCE_PATH),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )

    assert completed.returncode == 0
    assert json.loads(completed.stdout)["valid"] is True
