from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from neural_geometry.system_resonance_g3r import (
    canonical_json_sha256,
    load_json,
    sha256_file,
    write_json,
    write_jsonl,
)
from neural_geometry.system_resonance_g5_execution import (
    COST_SCHEMA_VERSION,
    EXECUTION_PROTOCOL_ID,
    LOCK_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    MODEL_ID,
    MODEL_REVISION,
    PACKAGE_PATHS,
    PACKAGE_SCHEMA_VERSION,
    RECORD_SCHEMA_VERSION,
    RESULT_SCHEMA_VERSION,
    TELEMETRY_SCHEMA_VERSION,
    _artifact_hashes,
    _build_checks,
    build_package,
    forward_hidden_states,
    generate_scientific_records,
    validate_execution_binding,
    validate_execution_protocol,
    validate_local_package,
    validate_preflight_receipt,
    validate_scientific_records,
)
from neural_geometry.system_resonance_g5_localization import (
    FORMAL_V1_METRIC_NAMES,
    _SyntheticReplayModel,
    direct_replay_interval,
    evaluate_record_table,
    ordered_metric_vector_at_token,
    select_observer_token,
    validate_design_protocol,
)


ROOT = Path(__file__).resolve().parents[1]
CONSUMER_ROOT = ROOT.parent / "systems-resonance"
DESIGN_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.6.json"
)
READINESS_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.6.json"
)
CONSUMED_V05_DESIGN_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.5.json"
)
CONSUMED_V05_READINESS_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.5.json"
)
RETIRED_V02_DESIGN_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.2.json"
)
RETIRED_V03_READINESS_PATH = (
    CONSUMER_ROOT
    / "protocols"
    / "neural-geometry-pythia410m-g5-fixed-map-localization-execution-preflight.v0.3.json"
)


def _bundle() -> dict[str, Any]:
    return validate_design_protocol(
        load_json(DESIGN_PATH),
        protocol_path=DESIGN_PATH,
        consumer_repo_root=CONSUMER_ROOT,
    )


class _FakeScientificModel(_SyntheticReplayModel):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=24, hidden_size=3)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: Any,
    ) -> SimpleNamespace:
        assert "position_ids" not in kwargs, "forward path must not add a 2D position_ids override"
        assert kwargs.get("output_hidden_states") is True
        assert kwargs.get("use_cache") is False
        del attention_mask
        hidden = input_ids.to(dtype=torch.float32).unsqueeze(-1).repeat(1, 1, 3)
        states: list[torch.Tensor] = [hidden]
        for index, layer in enumerate(self.gpt_neox.layers):
            hidden = layer(hidden)
            if index == 23:
                hidden = self.gpt_neox.final_layer_norm(hidden)
            states.append(hidden)
        return SimpleNamespace(hidden_states=tuple(states))


class _FakeTokenizer:
    def __call__(
        self, prompt_texts: list[str], *, return_tensors: str, padding: bool
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        assert padding is True
        count = len(prompt_texts)
        input_ids = torch.arange(count * 4, dtype=torch.long).reshape(count, 4)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
        }


def _prompt_loader(_: Path, prompt_set_id: str) -> SimpleNamespace:
    roster_row = next(
        row
        for row in _bundle()["assignment_lock"]["roster"]
        if row["prompt_set_id"] == prompt_set_id
    )
    prompt_ids = [
        f"{prompt_set_id}-{index}" for index in range(roster_row["prompt_count"])
    ]
    return SimpleNamespace(
        prompt_set_id=prompt_set_id,
        prompt_ids=prompt_ids,
        prompt_texts=[f"fixture {index}" for index in range(len(prompt_ids))],
        checksum=roster_row["sha256"],
    )


def _metric_vector(
    *,
    full_sequence_state: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_set: Any,
    metric_protocol: Mapping[str, Any],
    token_position: str,
) -> tuple[list[float], dict[str, Any]]:
    del metric_protocol
    selected = select_observer_token(
        full_sequence_state, attention_mask, token_position
    ).float()
    center = float(selected.mean()) + len(prompt_set.prompt_set_id) / 100.0
    vector = [center, center / 2.0, center / 4.0, center / 8.0]
    unit_count = len(prompt_set.prompt_ids)
    pair_count = unit_count * (unit_count - 1) // 2
    neighbor_pair_count = unit_count
    return vector, {
        "observer_token_position": token_position,
        "local_radius": 1.0,
        "metric_names": list(FORMAL_V1_METRIC_NAMES),
        "metrics": {
            name: vector[index]
            for index, name in enumerate(FORMAL_V1_METRIC_NAMES)
        },
        "neighbor_pair_count": neighbor_pair_count,
        "pair_count": pair_count,
        "scale_fit": 123.0,
        "unit_count": unit_count,
        "distance_summary": {
            "pair_count": pair_count,
            "distance_unit_count": unit_count,
            "structure_neighbor_pair_count": neighbor_pair_count,
            "non_neighbor_pair_count": pair_count - neighbor_pair_count,
        },
    }


def _replay(**kwargs: Any) -> torch.Tensor:
    from neural_geometry.system_resonance_g5_localization import direct_replay_interval

    return direct_replay_interval(
        **kwargs,
        causal_mask=torch.ones((1,), dtype=torch.float32),
    )


@pytest.fixture(scope="module")
def scientific_table() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bundle = _bundle()
    records, _ = generate_scientific_records(
        model=_FakeScientificModel(),
        tokenizer=_FakeTokenizer(),
        repo_root=ROOT,
        bundle=bundle,
        prompt_loader=_prompt_loader,
        metric_vector=_metric_vector,
        replay_interval=_replay,
    )
    return bundle, records


def test_unarmed_v06_protocol_cannot_authorize_the_model_entrypoint() -> None:
    with pytest.raises(ValueError, match="authorization"):
        validate_execution_protocol(
            load_json(READINESS_PATH),
            protocol_path=READINESS_PATH,
            design_protocol_path=DESIGN_PATH,
            readiness_protocol_path=READINESS_PATH,
            repo_root=ROOT,
            consumer_repo_root=CONSUMER_ROOT,
            design_bundle=_bundle(),
        )


def test_retired_v03_readiness_and_v02_design_are_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported or unauthorized"):
        validate_execution_protocol(
            load_json(RETIRED_V03_READINESS_PATH),
            protocol_path=RETIRED_V03_READINESS_PATH,
            design_protocol_path=DESIGN_PATH,
            readiness_protocol_path=READINESS_PATH,
            repo_root=ROOT,
            consumer_repo_root=CONSUMER_ROOT,
            design_bundle=_bundle(),
        )
    with pytest.raises(ValueError, match="not the required"):
        validate_execution_binding(
            protocol_path=READINESS_PATH,
            design_protocol_path=RETIRED_V02_DESIGN_PATH,
            readiness_protocol_path=READINESS_PATH,
            preflight_path=READINESS_PATH,
            repo_root=ROOT,
            consumer_repo_root=CONSUMER_ROOT,
        )
    with pytest.raises(ValueError, match="not the required"):
        validate_execution_binding(
            protocol_path=CONSUMED_V05_READINESS_PATH,
            design_protocol_path=CONSUMED_V05_DESIGN_PATH,
            readiness_protocol_path=CONSUMED_V05_READINESS_PATH,
            preflight_path=CONSUMED_V05_READINESS_PATH,
            repo_root=ROOT,
            consumer_repo_root=CONSUMER_ROOT,
        )


def test_future_v06_static_contract_is_exact_before_source_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Derive the synthetic in-memory armed protocol from the real consumer
    # binding in memory only; the on-disk protocol is never modified and no
    # model, cache, or split is consumed.
    protocol = copy.deepcopy(load_json(READINESS_PATH))
    protocol["contract_status"] = "one_shot_localization_execution_authorized"
    protocol["authorization"] = {
        "execution_authorized": True,
        "model_cache_access_authorized": True,
        "model_load_authorized": True,
        "neural_lab_access_authorized": True,
        "record_generation_authorized": True,
        "localization_measurement_authorized": True,
        "cost_profile_evaluation_authorized": True,
        "explicit_one_shot_authorization_present": True,
        "authorization_consumed_on_first_model_load_attempt": True,
        "shortcut_refit_authorized": False,
        "boundary_primary_authorized": False,
        "replication_authorized": False,
        "upstream_repository_mutation_authorized": False,
        "atlas_admission_authorized": False,
        "resonance_episode_evaluation_authorized": False,
        "product_promotion_authorized": False,
        "retry_under_same_protocol_authorized": False,
    }
    protocol["predecessor_bindings"] = {
        "design_protocol": {
            "protocol_id": "pythia410m-g5-fixed-map-localization-preregistration.v0.6",
            "path": DESIGN_PATH.relative_to(CONSUMER_ROOT).as_posix(),
            "sha256": sha256_file(DESIGN_PATH),
        },
        "execution_readiness_preflight": {
            "protocol_id": EXECUTION_PROTOCOL_ID,
            "path": READINESS_PATH.relative_to(CONSUMER_ROOT).as_posix(),
            "sha256": sha256_file(READINESS_PATH),
        },
    }
    protocol["source_bindings"] = {"producer": {}, "consumer": {}}
    protocol["model_binding"]["attestation_manifest_sha256"] = "1" * 64
    protocol["prospective_execution"] = {
        "one_shot_run_id": "pythia410m-g5-localization-test-v0.6",
        "authorized_attempt_count": 1,
        "maximum_attempt_count": 1,
        "no_overwrite_required": True,
        "retry_under_same_protocol_permitted": False,
    }
    protocol_path = tmp_path / "protocol.json"
    write_json(protocol_path, protocol)

    monkeypatch.setattr(
        "neural_geometry.system_resonance_g5_execution._verify_repository_binding",
        lambda _root, _binding, *, label, required_roles: (
            "a" * 40 if label == "producer" else "b" * 40
        ),
    )
    result = validate_execution_protocol(
        protocol,
        protocol_path=protocol_path,
        design_protocol_path=DESIGN_PATH,
        readiness_protocol_path=READINESS_PATH,
        repo_root=ROOT,
        consumer_repo_root=CONSUMER_ROOT,
        design_bundle=_bundle(),
    )

    assert result["valid"] is True
    assert result["producer_commit"] == "a" * 40
    assert result["consumer_commit"] == "b" * 40
    assert result["one_shot_run_id"] == "pythia410m-g5-localization-test-v0.6"


def test_future_preflight_binds_authority_and_all_absent_paths(tmp_path: Path) -> None:
    binding = {
        "protocol_sha256": "1" * 64,
        "one_shot_run_id": "pythia410m-g5-localization-test-v0.6",
        "producer_commit": "2" * 40,
        "consumer_commit": "3" * 40,
    }
    receipt = {
        "schema_version": "system-resonance-neural-g5-execution-preflight.v0.6",
        "valid": True,
        "execution_ready": True,
        "scientific_execution_authorized": True,
        "replication_authorized": False,
        "shortcut_refit_authorized": False,
        "protocol_sha256": binding["protocol_sha256"],
        "one_shot_run_id": binding["one_shot_run_id"],
        "producer_commit": binding["producer_commit"],
        "consumer_commit": binding["consumer_commit"],
        "producer_must_revalidate_model_bytes": True,
        "authorization_consumed_on_model_load_attempt": True,
        "package_dir": str(tmp_path / "package"),
        "attempt_receipt": str(tmp_path / "attempt.json"),
        "failure_receipt": str(tmp_path / "failure.json"),
    }
    receipt["receipt_sha256"] = canonical_json_sha256(receipt)
    receipt_path = tmp_path / "preflight.json"
    write_json(receipt_path, receipt)

    result = validate_preflight_receipt(
        receipt, receipt_path=receipt_path, binding=binding
    )
    assert result["valid"] is True
    assert result["package_dir"] == receipt["package_dir"]

    drifted = copy.deepcopy(receipt)
    drifted["replication_authorized"] = True
    with pytest.raises(ValueError, match="preflight is invalid"):
        validate_preflight_receipt(
            drifted, receipt_path=receipt_path, binding=binding
        )


def test_fake_runtime_exercises_exact_scientific_record_path_without_model_access(
    scientific_table: tuple[dict[str, Any], list[dict[str, Any]]],
) -> None:
    bundle, records = scientific_table
    validation = validate_scientific_records(records, bundle)

    assert validation == {
        "valid": True,
        "record_count": 234,
        "cell_count": 9,
        "opened_group_count": 26,
        "replication_opened": False,
    }
    assert len({row["cell_id"] for row in records}) == 9
    assert len({row["group_id"] for row in records}) == 26
    assert all(row["schema_version"] == RECORD_SCHEMA_VERSION for row in records)
    assert all(row["role"] != "replication" for row in records)
    assert all(row["direct_replay_fidelity_passed"] for row in records)
    assert {row["source_token_position"] for row in records} == {
        "final_token",
        "penultimate_token",
    }


@pytest.mark.parametrize(("source", "target"), [(4, 16), (8, 24), (12, 24)])
def test_generic_replay_matches_a_tiny_real_gpt_neox_architecture(
    source: int, target: int
) -> None:
    torch.manual_seed(20260802)
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=24,
            num_attention_heads=2,
            max_position_embeddings=32,
            use_cache=False,
        )
    ).eval()
    input_ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    position_ids = torch.arange(5).unsqueeze(0).expand(2, -1)
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        replay = direct_replay_interval(
            model=model,
            source_state=outputs.hidden_states[source],
            attention_mask=attention_mask,
            position_ids=position_ids,
            source_layer_index=source,
            target_layer_index=target,
        )

    assert torch.equal(replay, outputs.hidden_states[target])


def test_forward_hidden_states_never_adds_position_ids_override() -> None:
    calls: dict[str, Any] = {}

    def probe(**kwargs: Any) -> SimpleNamespace:
        calls.update(kwargs)
        return SimpleNamespace()

    result = forward_hidden_states(
        probe,
        {
            "input_ids": torch.zeros((1, 2), dtype=torch.long),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
        },
    )
    assert isinstance(result, SimpleNamespace)
    assert "position_ids" not in calls
    assert calls["use_cache"] is False
    assert calls["output_hidden_states"] is True


def test_forward_hidden_states_matches_layer_12_to_24_with_zero_drift() -> None:
    torch.manual_seed(20260802)
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=24,
            num_attention_heads=2,
            max_position_embeddings=32,
            use_cache=False,
        )
    ).eval()
    input_ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    position_ids = torch.arange(5).unsqueeze(0).expand(2, -1)
    with torch.inference_mode():
        outputs = forward_hidden_states(
            model, {"input_ids": input_ids, "attention_mask": attention_mask}
        )
        replay = direct_replay_interval(
            model=model,
            source_state=outputs.hidden_states[12],
            attention_mask=attention_mask,
            position_ids=position_ids,
            source_layer_index=12,
            target_layer_index=24,
        )
    drift = float(torch.max(torch.abs(replay - outputs.hidden_states[24])))
    assert drift == 0.0


def test_scientific_evaluator_uses_shared_frozen_map_and_retains_every_cell(
    scientific_table: tuple[dict[str, Any], list[dict[str, Any]]],
) -> None:
    bundle, records = scientific_table
    result, cost = evaluate_record_table(
        records,
        bundle,
        result_schema_version=RESULT_SCHEMA_VERSION,
        cost_schema_version=COST_SCHEMA_VERSION,
        protocol_id=EXECUTION_PROTOCOL_ID,
        protocol_sha256="1" * 64,
        model_loaded=True,
        scientific_gate_evaluated=True,
        claim_classification="test_scientific_record_path",
    )

    assert result["scientific_gate_evaluated"] is True
    assert result["model_loaded"] is True
    assert result["every_cell_reported"] is True
    assert result["all_cells_must_pass"] is False
    assert result["g4_candidate_regenerated"] is False
    assert len(result["cell_results"]) == 9
    assert all(row["scientific_gate_evaluated"] for row in result["cell_results"])
    assert cost["cell_count"] == 9
    assert cost["empirical_scaling_or_allometry_evaluated"] is False
    assert cost["measured_operational_savings"] is False


def test_scientific_record_validation_rejects_replication_and_raw_payloads(
    scientific_table: tuple[dict[str, Any], list[dict[str, Any]]],
) -> None:
    bundle, records = scientific_table
    replication = copy.deepcopy(records)
    replication[0]["role"] = "replication"
    with pytest.raises(ValueError, match="opened-group role drifted"):
        validate_scientific_records(replication, bundle)

    raw = copy.deepcopy(records)
    raw[0]["logits"] = [0.0]
    with pytest.raises(ValueError, match="forbidden raw payload"):
        validate_scientific_records(raw, bundle)


def test_scientific_record_validation_rejects_legacy_v0_metric_metadata(
    scientific_table: tuple[dict[str, Any], list[dict[str, Any]]],
) -> None:
    bundle, records = scientific_table
    proxy = copy.deepcopy(records)
    proxy[0]["input_metric_metadata"] = {
        "canonical_metric_ids": ["PS", "SO", "LGD", "PSE"],
        "claim_classification": (
            "g3r_metric_adapter_instrumentation_only_not_metric_validity"
        ),
        "metric_namespace": "canonical_sno_metrics_v0",
    }
    with pytest.raises(ValueError, match="metric basis drifted from formal-v1"):
        validate_scientific_records(proxy, bundle)

    missing_scale = copy.deepcopy(records)
    del missing_scale[0]["target_metric_metadata"]["scale_fit"]
    with pytest.raises(ValueError, match="scale_fit is invalid"):
        validate_scientific_records(missing_scale, bundle)

    wrong_order = copy.deepcopy(records)
    wrong_order[0]["target_metric_metadata"]["metric_names"] = [
        "PS",
        "SO",
        "LGD",
        "PSE",
    ]
    with pytest.raises(ValueError, match="metric basis drifted from formal-v1"):
        validate_scientific_records(wrong_order, bundle)


def _formal_shaped_metric_vector(
    *,
    full_sequence_state: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_set: Any,
    metric_protocol: Mapping[str, Any],
    token_position: str,
) -> tuple[list[float], dict[str, Any]]:
    from neural_geometry.smoke_gpt2 import distance_unit_metadata

    del metric_protocol
    selected = select_observer_token(
        full_sequence_state, attention_mask, token_position
    ).float()
    center = float(selected.mean()) + len(prompt_set.prompt_set_id) / 100.0
    vector = [center, center / 2.0, center / 4.0, center / 8.0]
    units = distance_unit_metadata(prompt_set)
    unit_count = len(units.unit_ids)
    pair_count = unit_count * (unit_count - 1) // 2
    neighbor_pair_count = unit_count
    return vector, {
        "observer_token_position": token_position,
        "local_radius": 1.0,
        "metric_names": list(FORMAL_V1_METRIC_NAMES),
        "metrics": {
            name: vector[index]
            for index, name in enumerate(FORMAL_V1_METRIC_NAMES)
        },
        "neighbor_pair_count": neighbor_pair_count,
        "pair_count": pair_count,
        "scale_fit": 123.0,
        "unit_count": unit_count,
        "distance_summary": {
            "pair_count": pair_count,
            "distance_unit_count": unit_count,
            "structure_neighbor_pair_count": neighbor_pair_count,
            "non_neighbor_pair_count": pair_count - neighbor_pair_count,
        },
    }


def test_scientific_records_use_structure_unit_pair_counts_for_aggregated_prompt_sets() -> None:
    from neural_geometry.prompt_sets import load_prompt_set

    bundle = _bundle()

    def prompt_loader(root: Path, prompt_set_id: str) -> Any:
        return load_prompt_set(root, prompt_set_id)

    records, _ = generate_scientific_records(
        model=_FakeScientificModel(),
        tokenizer=_FakeTokenizer(),
        repo_root=ROOT,
        bundle=bundle,
        prompt_loader=prompt_loader,
        metric_vector=_formal_shaped_metric_vector,
        replay_interval=_replay,
    )
    assert len(records) == 234

    # compass_octants_v0 has 24 prompts aggregated into 8 structure units:
    # C(8, 2) = 28 pairs, not C(24, 2) = 276.
    aggregated = [row for row in records if row["prompt_set_id"] == "compass_octants_v0"]
    assert len(aggregated) == 9
    assert {row["prompt_count"] for row in aggregated} == {24}
    assert {row["distance_unit_count"] for row in aggregated} == {8}
    assert {row["pair_count"] for row in aggregated} == {28}

    # weekdays_identity_control_v0 has no aggregation: 7 prompts = 7 units.
    unaggregated = [
        row for row in records if row["prompt_set_id"] == "weekdays_identity_control_v0"
    ]
    assert len(unaggregated) == 9
    assert {row["prompt_count"] for row in unaggregated} == {7}
    assert {row["distance_unit_count"] for row in unaggregated} == {7}
    assert {row["pair_count"] for row in unaggregated} == {21}

    # Using the prompt count instead of the distance-unit count fails closed.
    index = next(i for i, row in enumerate(records) if row["prompt_set_id"] == "compass_octants_v0")
    drifted_pairs = copy.deepcopy(records)
    drifted_pairs[index]["pair_count"] = 24 * 23 // 2
    with pytest.raises(ValueError, match="pair counts drifted"):
        validate_scientific_records(drifted_pairs, bundle)

    drifted_units = copy.deepcopy(records)
    drifted_units[index]["distance_unit_count"] = 24
    with pytest.raises(ValueError, match="pair counts drifted"):
        validate_scientific_records(drifted_units, bundle)

    impossible_units = copy.deepcopy(records)
    impossible_units[index]["distance_unit_count"] = 25
    with pytest.raises(ValueError, match="pair counts drifted"):
        validate_scientific_records(impossible_units, bundle)


def _write_reference_package(
    tmp_path: Path,
    bundle: dict[str, Any],
    records: list[dict[str, Any]],
) -> tuple[Path, Path]:
    execution_protocol_path = tmp_path / "execution-protocol.json"
    execution_protocol = {
        "schema_version": "neural-reducibility-localization-execution.v0.6",
        "protocol_id": EXECUTION_PROTOCOL_ID,
        "prospective_execution": {
            "one_shot_run_id": "pythia410m-g5-localization-test-v0.6"
        },
        "claims_not_supported": ["test package cannot support broader claims"],
    }
    write_json(execution_protocol_path, execution_protocol)
    execution_sha256 = sha256_file(execution_protocol_path)
    package = tmp_path / "package"
    lock = {
        "schema_version": LOCK_SCHEMA_VERSION,
        "one_shot_run_id": execution_protocol["prospective_execution"]["one_shot_run_id"],
        "protocol_sha256": execution_sha256,
        "source_binding_valid": True,
        "fresh_model_snapshot_byte_revalidation_passed": True,
        "locked_before_model_load": True,
        "authorization_consumed_on_model_load_attempt": True,
        "g4_map_refit": False,
        "g4_normalizer_refit": False,
        "replication_authorized": False,
    }
    result, cost = evaluate_record_table(
        records,
        bundle,
        result_schema_version=RESULT_SCHEMA_VERSION,
        cost_schema_version=COST_SCHEMA_VERSION,
        protocol_id=EXECUTION_PROTOCOL_ID,
        protocol_sha256=execution_sha256,
        model_loaded=True,
        scientific_gate_evaluated=True,
        claim_classification=(
            "exact_opened_roster_g5_localization_result_no_fresh_prompt_scaling_"
            "allometry_mechanism_resonance_or_product_claim"
        ),
    )
    checks = _build_checks(records, result, cost, lock)
    candidate_count = sum(
        row["classification"] == "candidate_fixed_map_neighbor"
        and row["atlas_scope_expansion_eligible"] is True
        for row in result["cell_results"]
    )
    write_json(package / PACKAGE_PATHS["measurement_lock"], lock)
    write_jsonl(package / PACKAGE_PATHS["records"], records)
    write_json(package / PACKAGE_PATHS["cell_results"], result)
    write_json(package / PACKAGE_PATHS["cost_ledger"], cost)
    write_json(package / PACKAGE_PATHS["checks"], checks)
    write_json(
        package / PACKAGE_PATHS["provenance"],
        {
            "scientific_execution_authorized": True,
            "replication_opened": False,
        },
    )
    write_json(
        package / PACKAGE_PATHS["telemetry"],
        {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "replication_group_count_opened": 0,
            "causal_lm_logits_materialized": False,
            "raw_prompts_logits_or_hidden_states_persisted": False,
            "wall_time_memory_io_storage_combined_with_flops": False,
        },
    )
    write_json(
        package / "package_manifest.json",
        {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "package_schema_version": PACKAGE_SCHEMA_VERSION,
            "package_id": "g5-scientific-test",
            "one_shot_run_id": execution_protocol["prospective_execution"]["one_shot_run_id"],
            "protocol_id": EXECUTION_PROTOCOL_ID,
            "protocol_sha256": execution_sha256,
            "artifacts": _artifact_hashes(package),
            "record_count": 234,
            "cell_count": 9,
            "candidate_final_token_cell_count": candidate_count,
            "scientific_candidate_found": candidate_count > 0,
            "complete": True,
            "atomic_publish": True,
            "manifest_written_last": True,
            "authorization_consumed": True,
            "replication_opened": False,
            "retry_under_same_protocol_authorized": False,
            "evidence_stage": "E2",
            "claims_not_supported": execution_protocol["claims_not_supported"],
        },
    )
    return execution_protocol_path, package


def test_scientific_package_replay_is_exact_and_tamper_evident(
    tmp_path: Path,
    scientific_table: tuple[dict[str, Any], list[dict[str, Any]]],
) -> None:
    bundle, records = scientific_table
    protocol_path, package = _write_reference_package(tmp_path, bundle, records)

    report = validate_local_package(
        package_dir=package,
        execution_protocol_path=protocol_path,
        design_protocol_path=DESIGN_PATH,
        consumer_repo_root=CONSUMER_ROOT,
    )
    assert report["valid"] is True
    assert report["record_count"] == 234
    assert report["replication_opened"] is False

    record_path = package / PACKAGE_PATHS["records"]
    tampered = record_path.read_text(encoding="utf-8").splitlines()
    primary_index = next(
        index
        for index, line in enumerate(tampered)
        if json.loads(line)["role"] == "primary_evaluation"
    )
    primary = json.loads(tampered[primary_index])
    primary["target_vector"][0] += 0.5
    tampered[primary_index] = json.dumps(primary, sort_keys=True)
    record_path.write_text("\n".join(tampered) + "\n", encoding="utf-8")
    manifest_path = package / "package_manifest.json"
    manifest = load_json(manifest_path)
    manifest["artifacts"]["records"] = {
        "path": PACKAGE_PATHS["records"],
        "sha256": sha256_file(record_path),
        "size_bytes": record_path.stat().st_size,
    }
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="metric metadata disagrees with vector"):
        validate_local_package(
            package_dir=package,
            execution_protocol_path=protocol_path,
            design_protocol_path=DESIGN_PATH,
            consumer_repo_root=CONSUMER_ROOT,
        )


def test_attempt_receipt_precedes_model_loader_and_failure_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _bundle()
    protocol_path = tmp_path / "protocol.json"
    write_json(protocol_path, {"claims_not_supported": []})
    attestation_contract = tmp_path / "attestation-contract.json"
    write_json(attestation_contract, {})
    attestation_package = tmp_path / "attestation-package"
    attestation_manifest = attestation_package / "package_manifest.json"
    write_json(attestation_manifest, {"package_id": "attestation-test"})
    attempt = tmp_path / "attempt.json"
    failure = tmp_path / "failure.json"
    output = tmp_path / "output"
    model_binding = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "attestation_package_id": "attestation-test",
        "attestation_manifest_sha256": sha256_file(attestation_manifest),
    }
    monkeypatch.setattr(
        "neural_geometry.system_resonance_g5_execution.validate_execution_binding",
        lambda **_: {
            "one_shot_run_id": "pythia410m-g5-localization-test-v0.6",
            "protocol_sha256": sha256_file(protocol_path),
            "receipt_sha256": "2" * 64,
            "producer_commit": "3" * 40,
            "consumer_commit": "4" * 40,
            "model_binding": model_binding,
            "design_bundle": bundle,
            "protocol": {"claims_not_supported": []},
            "package_dir": str(output),
            "attempt_receipt": str(attempt),
            "failure_receipt": str(failure),
        },
    )

    def snapshot_validator(**_: Any) -> dict[str, Any]:
        return {
            "valid": True,
            "package_id": "attestation-test",
            "exact_file_count": 8,
            "total_size_bytes": 1_824_952_788,
            "model_loaded": False,
        }

    def refusing_loader(_: Mapping[str, Any], __: Path) -> tuple[Any, Any]:
        assert attempt.is_file()
        raise RuntimeError("synthetic refusal after attempt lock")

    args = argparse.Namespace(
        repo_root=ROOT,
        consumer_repo_root=CONSUMER_ROOT,
        protocol=protocol_path,
        design_protocol=DESIGN_PATH,
        readiness_protocol=READINESS_PATH,
        preflight=tmp_path / "preflight.json",
        attestation_contract=attestation_contract,
        attestation_package=attestation_package,
        hf_hub_cache=tmp_path / "cache",
        output_dir=output,
        attempt_receipt=attempt,
        failure_receipt=failure,
    )
    with pytest.raises(RuntimeError, match="synthetic refusal"):
        build_package(
            args,
            model_loader=refusing_loader,
            snapshot_validator=snapshot_validator,
        )

    assert attempt.is_file()
    attempt_receipt = load_json(attempt)
    assert attempt_receipt["authorization_consumed"] is True
    assert attempt_receipt["model_load_is_next_guarded_action"] is True
    assert failure.is_file()
    assert load_json(failure)["authorization_consumed"] is True
    assert not output.exists()
