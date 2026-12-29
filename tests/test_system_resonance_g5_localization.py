from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import pytest
import torch

from neural_geometry.system_resonance_g3r import (
    canonical_json_sha256,
    load_json,
    sha256_file,
)
from neural_geometry.system_resonance_g5_localization import (
    EXPECTED_FINAL_TOKEN_CELLS,
    EXPECTED_OBSERVER_CELL,
    FORMAL_V1_METRIC_NAMES,
    PACKAGE_PATHS,
    _SyntheticReplayModel,
    build_package,
    cell_cost_entries,
    direct_replay_interval,
    evaluate_synthetic_fixture,
    expected_structure_distances,
    formal_v1_metric_vector_at_token,
    generate_synthetic_fixture,
    observer_attention_mask,
    package_symlinks,
    replay_parameter_count,
    select_observer_token,
    validate_design_protocol,
    validate_package,
    validate_synthetic_fixture,
)


ROOT = Path(__file__).resolve().parents[1]
CONSUMER_ROOT = ROOT.parent / "systems-resonance"
PROTOCOL_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.4.json"
)
PROTOCOL_V05_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.5.json"
)
PROTOCOL_V06_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.6.json"
)
RETIRED_V02_PROTOCOL_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.2.json"
)


def _protocol() -> dict:
    return load_json(PROTOCOL_PATH)


def _bundle() -> dict:
    return validate_design_protocol(
        _protocol(),
        protocol_path=PROTOCOL_PATH,
        consumer_repo_root=CONSUMER_ROOT,
    )


def _build(tmp_path: Path) -> Path:
    output = tmp_path / "package"
    build_package(
        argparse.Namespace(
            repo_root=ROOT,
            consumer_repo_root=CONSUMER_ROOT,
            protocol=PROTOCOL_PATH,
            output_dir=output,
        )
    )
    return output


def test_design_binding_freezes_map_roster_and_no_authorization() -> None:
    bundle = _bundle()
    protocol = bundle["protocol"]
    design = protocol["measurement_design"]

    assert bundle["valid"] is True
    assert bundle["schema_version"] == "neural-reducibility-localization-preregistration.v0.4"
    assert bundle["protocol_sha256"] == (
        "85ccae425408f77875649871c2101e013d668db698a9c89ec6dae508bbc55272"
    )
    assert bundle["model_load_authorized"] is False
    assert bundle["scientific_execution_authorized"] is False
    assert len(bundle["opened_assignments"]) == 26
    assert len(bundle["sealed_assignments"]) == 0
    assert bundle["opened_group_count"] == 26
    assert bundle["record_count"] == 234
    assert bundle["expected_role_counts"] == {
        "shortcut_training": 14,
        "shortcut_calibration": 6,
        "primary_evaluation": 6,
    }
    assert protocol["measurement_design"]["prompt_roster"][
        "sealed_replication_group_count"
    ] == 4
    assert protocol["measurement_design"]["prompt_roster"][
        "sealed_replication_family"
    ] == "letters"
    assert [
        (
            row["cell_id"],
            row["axis_id"],
            row["source_layer_index"],
            row["target_layer_index"],
            row["horizon"],
        )
        for row in design["final_token_neighbor_cells"]
    ] == EXPECTED_FINAL_TOKEN_CELLS
    observer = design["observer_ablation_cell"]
    assert (
        observer["cell_id"],
        observer["axis_id"],
        observer["source_layer_index"],
        observer["target_layer_index"],
        observer["horizon"],
    ) == EXPECTED_OBSERVER_CELL


def test_v05_design_binding_freezes_successor_identity_and_consumed_v04() -> None:
    protocol = load_json(PROTOCOL_V05_PATH)
    bundle = validate_design_protocol(
        protocol,
        protocol_path=PROTOCOL_V05_PATH,
        consumer_repo_root=CONSUMER_ROOT,
        required_schema_version=(
            "neural-reducibility-localization-preregistration.v0.5"
        ),
    )

    assert bundle["valid"] is True
    assert bundle["schema_version"] == (
        "neural-reducibility-localization-preregistration.v0.5"
    )
    assert bundle["protocol_sha256"] == (
        "83f8e24f8fc84bae1dfb95c976229e1867187bad0aefd0c612135d55698c886d"
    )
    assert bundle["model_load_authorized"] is False
    assert bundle["scientific_execution_authorized"] is False
    assert bundle["opened_group_count"] == 26
    assert bundle["record_count"] == 234
    assert bundle["measurement_cell_count"] == 9
    consumed = {
        row["protocol_id"]: row for row in protocol["consumed_predecessors"]
    }
    assert consumed[
        "pythia410m-g5-fixed-map-localization-execution.v0.4"
    ]["status"] == "consumed_failed_no_retry"
    assert consumed[
        "pythia410m-g5-fixed-map-localization-execution.v0.4"
    ]["consumed_one_shot_run_id"] == (
        "pythia410m-g5-localization-20261224-v0.4"
    )


def test_v05_design_synthetic_package_build_and_validation(tmp_path: Path) -> None:
    output = tmp_path / "package-v05"
    build_package(
        argparse.Namespace(
            repo_root=ROOT,
            consumer_repo_root=CONSUMER_ROOT,
            protocol=PROTOCOL_V05_PATH,
            output_dir=output,
        )
    )
    validation = validate_package(
        package_dir=output,
        protocol_path=PROTOCOL_V05_PATH,
        consumer_repo_root=CONSUMER_ROOT,
    )
    assert validation["valid"] is True
    assert validation["protocol_id"] == (
        "pythia410m-g5-fixed-map-localization-preregistration.v0.5"
    )
    assert validation["record_count"] == 234
    assert validation["model_loaded"] is False


def test_v06_design_binding_freezes_successor_identity_and_consumed_v05() -> None:
    protocol = load_json(PROTOCOL_V06_PATH)
    bundle = validate_design_protocol(
        protocol,
        protocol_path=PROTOCOL_V06_PATH,
        consumer_repo_root=CONSUMER_ROOT,
        required_schema_version=(
            "neural-reducibility-localization-preregistration.v0.6"
        ),
    )

    assert bundle["valid"] is True
    assert bundle["schema_version"] == (
        "neural-reducibility-localization-preregistration.v0.6"
    )
    assert bundle["protocol_sha256"] == (
        "b9bbd4cb4550ef049775c021af87b11d9c9e753562d815a352efe6e2094341d3"
    )
    assert bundle["model_load_authorized"] is False
    assert bundle["scientific_execution_authorized"] is False
    assert bundle["opened_group_count"] == 26
    assert bundle["record_count"] == 234
    assert bundle["measurement_cell_count"] == 9
    consumed = {
        row["protocol_id"]: row for row in protocol["consumed_predecessors"]
    }
    v05_exec = consumed[
        "pythia410m-g5-fixed-map-localization-execution.v0.5"
    ]
    assert v05_exec["status"] == "consumed_completed_no_candidate_no_retry"
    assert v05_exec["consumed_one_shot_run_id"] == (
        "pythia410m-g5-localization-20261225-v0.5"
    )
    assert v05_exec["retry_under_same_protocol_permitted"] is False


def test_formal_v1_metric_vector_uses_g4_observables_not_v0_proxy() -> None:
    import torch
    from neural_geometry.cyclic_sno_metric_bridge import (
        build_full_rank_formal_v1_target_vector,
    )
    from neural_geometry.prompt_sets import load_prompt_set
    from neural_geometry.smoke_gpt2 import (
        aggregate_prompt_vectors,
        pairwise_distance_matrix,
    )

    prompt_set = load_prompt_set(ROOT, "clock_hours_v0")
    generator = torch.Generator().manual_seed(20261225)
    hidden = torch.randn((len(prompt_set.prompt_texts), 5, 16), generator=generator)
    attention_mask = torch.ones((len(prompt_set.prompt_texts), 5), dtype=torch.long)
    metric_protocol = {
        "metric_names": list(FORMAL_V1_METRIC_NAMES),
        "local_radius": 1.0,
    }

    vector, metadata = formal_v1_metric_vector_at_token(
        full_sequence_state=hidden,
        attention_mask=attention_mask,
        prompt_set=prompt_set,
        metric_protocol=metric_protocol,
        token_position="final_token",
    )

    selected = hidden[:, -1, :].detach().float().cpu()
    units = aggregate_prompt_vectors(selected, prompt_set)
    matrix = pairwise_distance_matrix(units, "cosine_distance")
    expected, neighbor_mask = expected_structure_distances(prompt_set)
    observed = [
        float(matrix[left, right].item())
        for left in range(units.shape[0])
        for right in range(left + 1, units.shape[0])
    ]
    scale_fit = float(
        sum(e * o for e, o in zip(expected, observed))
        / sum(o * o for o in observed)
    )
    expected_values = build_full_rank_formal_v1_target_vector(
        expected_distances=expected,
        observed_distances=observed,
        neighbor_mask=neighbor_mask,
        scale_fit=scale_fit,
        local_radius=1.0,
    )
    assert metadata["metric_names"] == list(FORMAL_V1_METRIC_NAMES)
    assert metadata["scale_fit"] == pytest.approx(scale_fit)
    assert metadata["pair_count"] == len(expected)
    assert metadata["neighbor_pair_count"] == sum(neighbor_mask)
    assert vector == pytest.approx(
        [expected_values[name] for name in FORMAL_V1_METRIC_NAMES]
    )
    assert "canonical_metric_ids" not in metadata
    assert metadata["metrics"]["LGD_v1"] != metadata["metrics"]["PSE_v1"]

    with pytest.raises(ValueError, match="frozen G4 metric name order"):
        formal_v1_metric_vector_at_token(
            full_sequence_state=hidden,
            attention_mask=attention_mask,
            prompt_set=prompt_set,
            metric_protocol={
                "metric_names": ["PS", "SO", "LGD", "PSE"],
                "local_radius": 1.0,
            },
            token_position="final_token",
        )


def test_protocol_hash_drift_requires_new_version(tmp_path: Path) -> None:
    changed_path = tmp_path / "protocol.json"
    changed_path.write_text(PROTOCOL_PATH.read_text(encoding="utf-8") + "\n")

    with pytest.raises(ValueError, match="design hash drifted"):
        validate_design_protocol(
            _protocol(),
            protocol_path=changed_path,
            consumer_repo_root=CONSUMER_ROOT,
        )


def test_v04_design_validator_rejects_retired_v02_and_vice_versa() -> None:
    with pytest.raises(ValueError, match="is not the required"):
        validate_design_protocol(
            load_json(RETIRED_V02_PROTOCOL_PATH),
            protocol_path=RETIRED_V02_PROTOCOL_PATH,
            consumer_repo_root=CONSUMER_ROOT,
            required_schema_version=(
                "neural-reducibility-localization-preregistration.v0.4"
            ),
        )
    # Historical v0.2 dispatch remains available for conformance replay only.
    historical = validate_design_protocol(
        load_json(RETIRED_V02_PROTOCOL_PATH),
        protocol_path=RETIRED_V02_PROTOCOL_PATH,
        consumer_repo_root=CONSUMER_ROOT,
    )
    assert historical["valid"] is True
    assert historical["opened_group_count"] == 30
    assert historical["record_count"] == 270


def test_observer_selection_supports_final_and_penultimate_right_padding() -> None:
    hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.long)

    final = select_observer_token(hidden, mask, "final_token")
    penultimate = select_observer_token(hidden, mask, "penultimate_token")

    assert torch.equal(final, torch.stack([hidden[0, 2], hidden[1, 4]]))
    assert torch.equal(penultimate, torch.stack([hidden[0, 1], hidden[1, 3]]))
    with pytest.raises(ValueError, match="two observed tokens"):
        observer_attention_mask(torch.tensor([[1, 0, 0]]), "penultimate_token")
    with pytest.raises(ValueError, match="contiguous right padding"):
        observer_attention_mask(torch.tensor([[0, 1, 1]]), "final_token")


@pytest.mark.parametrize(
    ("source", "target", "terminal_norm", "expected_parameters"),
    [
        (4, 16, False, sum(range(5, 17))),
        (8, 24, True, sum(range(9, 25)) + 3),
        (12, 24, True, sum(range(13, 25)) + 3),
    ],
)
def test_generic_replay_uses_exact_interval_and_terminal_norm_only_at_layer_24(
    source: int,
    target: int,
    terminal_norm: bool,
    expected_parameters: int,
) -> None:
    model = _SyntheticReplayModel()
    state = torch.zeros((2, 5, 3), dtype=torch.float32)
    mask = torch.ones((2, 5), dtype=torch.long)
    position_ids = torch.arange(5).unsqueeze(0).repeat(2, 1)

    replay = direct_replay_interval(
        model=model,
        source_state=state,
        attention_mask=mask,
        position_ids=position_ids,
        source_layer_index=source,
        target_layer_index=target,
        causal_mask=torch.ones((1,), dtype=torch.float32),
    )
    expected_value = float(sum(range(source + 1, target + 1)))
    if terminal_norm:
        expected_value *= 2.0

    assert torch.equal(replay, torch.full_like(replay, expected_value))
    assert replay_parameter_count(
        model,
        source_layer_index=source,
        target_layer_index=target,
    ) == expected_parameters


def test_cost_accounting_changes_with_cell_interval() -> None:
    short = cell_cost_entries(
        group_id="group",
        cell_id="short",
        prompt_count=12,
        active_token_count=144,
        hidden_width=1024,
        pair_count=66,
        replay_parameter_count_value=100,
        horizon=8,
    )
    long = cell_cost_entries(
        group_id="group",
        cell_id="long",
        prompt_count=12,
        active_token_count=144,
        hidden_width=1024,
        pair_count=66,
        replay_parameter_count_value=200,
        horizon=16,
    )

    assert long["baseline_execution_flops"] == 2 * short["baseline_execution_flops"]
    assert long["baseline_verification_flops"] == 2 * short["baseline_verification_flops"]
    assert long["shortcut_frame_flops"] == short["shortcut_frame_flops"]


def test_fixture_is_deterministic_complete_and_contains_no_neural_payload() -> None:
    bundle = _bundle()
    first = generate_synthetic_fixture(bundle, protocol_path=PROTOCOL_PATH)
    second = generate_synthetic_fixture(bundle, protocol_path=PROTOCOL_PATH)

    assert canonical_json_sha256(first) == canonical_json_sha256(second)
    assert validate_synthetic_fixture(first, bundle)["valid"] is True
    assert len(first["records"]) == 234
    assert len({row["cell_id"] for row in first["records"]}) == 9
    assert all(row["role"] != "replication" for row in first["records"])
    assert first["model_loaded"] is False
    assert first["raw_neural_payload_present"] is False

    raw_payload = copy.deepcopy(first)
    raw_payload["records"][0]["activation_tensor"] = [1.0]
    with pytest.raises(ValueError, match="forbidden raw-payload marker"):
        validate_synthetic_fixture(raw_payload, bundle)


def test_every_cell_is_retained_independently_with_continuous_controls() -> None:
    bundle = _bundle()
    fixture = generate_synthetic_fixture(bundle, protocol_path=PROTOCOL_PATH)
    result, cost = evaluate_synthetic_fixture(fixture, bundle)

    assert result["every_cell_reported"] is True
    assert result["all_cells_must_pass"] is False
    assert result["scientific_gate_evaluated"] is False
    assert len(result["cell_results"]) == 9
    assert cost["cell_count"] == 9
    assert cost["profile_blending_performed"] is False
    assert cost["empirical_scaling_or_allometry_evaluated"] is False
    assert all(
        row["g5_localization_measurement_flops"]
        == sum(row["g5_localization_measurement_components"].values())
        for row in cost["cell_profiles"]
    )
    assert all(
        row["g5_localization_measurement_cost_charged_to_recurring_shortcut"]
        is False
        for row in cost["cell_profiles"]
    )
    for cell in result["cell_results"]:
        assert len(cell["candidate_error"]["group_rmse"]) == 6
        assert len(cell["group_results"]) == 6
        assert set(cell["prompt_strata_counts"]) == {
            "base_task_prompt_set",
            "shuffled_label_control",
            "multitemplate_variant",
            "identity_or_line_order_control",
        }
        assert set(cell["controls"]) == {
            "frozen_g4_v04_training_mean",
            "same_cell_source_persistence",
            "coupled_family_block_permutation_B1000_seed_73021",
            "frozen_g4_v04_flat_feature_ablation",
        }


def test_package_build_and_validation_are_atomic_and_exact(tmp_path: Path) -> None:
    output = _build(tmp_path)
    validation = validate_package(
        package_dir=output,
        protocol_path=PROTOCOL_PATH,
        consumer_repo_root=CONSUMER_ROOT,
    )

    assert validation["valid"] is True
    assert validation["required_checks_passed"] == 13
    assert validation["record_count"] == 234
    assert validation["model_loaded"] is False
    assert validation["scientific_gate_evaluated"] is False
    assert {
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file()
    } == set(PACKAGE_PATHS.values()) | {"package_manifest.json"}
    assert (tmp_path / "package.synthetic-attempt.json").is_file()

    with pytest.raises(FileExistsError, match="already exists"):
        _build(tmp_path)


def test_package_validation_rejects_rehashed_result_tampering(tmp_path: Path) -> None:
    output = _build(tmp_path)
    result_path = output / PACKAGE_PATHS["cell_results"]
    result = load_json(result_path)
    result["cell_results"][0]["candidate_error"]["macro_error"] += 0.25
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_path = output / "package_manifest.json"
    manifest = load_json(manifest_path)
    manifest["artifacts"]["cell_results"]["sha256"] = sha256_file(result_path)
    manifest["artifacts"]["cell_results"]["size_bytes"] = result_path.stat().st_size
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="deterministic replay disagrees"):
        validate_package(
            package_dir=output,
            protocol_path=PROTOCOL_PATH,
            consumer_repo_root=CONSUMER_ROOT,
        )


def test_package_validation_rejects_symlinks_before_content(tmp_path: Path) -> None:
    output = _build(tmp_path)
    link = output / "extra-link"
    link.symlink_to(output / "package_manifest.json")

    assert package_symlinks(output) == ["extra-link"]
    with pytest.raises(ValueError, match="contains symlinks"):
        validate_package(
            package_dir=output,
            protocol_path=PROTOCOL_PATH,
            consumer_repo_root=CONSUMER_ROOT,
        )


def test_module_exposes_no_model_loader_or_scientific_execution_cli() -> None:
    source = (
        ROOT / "src/neural_geometry/system_resonance_g5_localization.py"
    ).read_text(encoding="utf-8")

    assert "from_pretrained" not in source
    assert "AutoModelForCausalLM" not in source
    assert "localization_measurement_authorized" not in source
    assert "replication_authorized" not in source
