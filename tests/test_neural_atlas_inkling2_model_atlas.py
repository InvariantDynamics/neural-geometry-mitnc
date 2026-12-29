from __future__ import annotations

import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import neural_geometry.neural_atlas_inkling2_model_atlas as atlas
from neural_geometry import inkling2_observer as observer
from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.inkling2_model_catalog import (
    CATALOG_CANONICAL_SHA256,
    CATALOG_ID,
    build_inkling2_model_catalog,
    validate_inkling2_model_catalog,
)
from neural_geometry.neural_atlas_inkling2_model_atlas import (
    AGGREGATE_PACKAGE_ROLES,
    CAPTURE_INTERFACE_STATE,
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_ID,
    CONTRACT_PATH,
    CONTRACT_SCHEMA_VERSION,
    HTML_VALIDATION_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    PACKAGE_FILE_SET,
    PROHIBITED_HTML_SUBSTRINGS,
    READ_MODEL_CLAIM_CLASSIFICATION,
    READ_MODEL_EVIDENCE_CLASS,
    READ_MODEL_FILE_NAME,
    READ_MODEL_ID,
    READ_MODEL_SCHEMA_VERSION,
    REQUIRED_HTML_TEXT,
    VALIDATION_SCHEMA_VERSION,
    build_inkling2_model_atlas_read_model,
    load_inkling2_model_atlas_package,
    render_inkling2_model_atlas_html,
    validate_inkling2_aggregate_package,
    validate_inkling2_model_atlas_contract,
    validate_inkling2_model_atlas_html,
    validate_inkling2_model_atlas_read_model,
    write_inkling2_model_atlas_package,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_CONTRACT = load_json_object(REPO_ROOT / CONTRACT_PATH)
CAPTURE_VISITS = [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]
ROLE_SEQUENCE = (
    ["shortcut_training"] * 14
    + ["shortcut_calibration"] * 6
    + ["primary_evaluation"] * 6
)
PLAN_CELLS = [
    {
        "cell_id": "fixed-gap-24__visit08-to32",
        "axis_id": "visit_position_fixed_gap_24",
        "source_visit": 8,
        "target_visit": 32,
        "horizon": 24,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-gap-24__visit12-to36",
        "axis_id": "visit_position_fixed_gap_24",
        "source_visit": 12,
        "target_visit": 36,
        "horizon": 24,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-gap-24__visit16-to40",
        "axis_id": "visit_position_fixed_gap_24",
        "source_visit": 16,
        "target_visit": 40,
        "horizon": 24,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-gap-24__visit20-to44",
        "axis_id": "visit_position_fixed_gap_24",
        "source_visit": 20,
        "target_visit": 44,
        "horizon": 24,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-target-48__visit16-to48",
        "axis_id": "horizon_fixed_target_visit_48",
        "source_visit": 16,
        "target_visit": 48,
        "horizon": 32,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-target-48__visit20-to48",
        "axis_id": "horizon_fixed_target_visit_48",
        "source_visit": 20,
        "target_visit": 48,
        "horizon": 28,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-target-48__visit28-to48",
        "axis_id": "horizon_fixed_target_visit_48",
        "source_visit": 28,
        "target_visit": 48,
        "horizon": 20,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-target-48__visit32-to48",
        "axis_id": "horizon_fixed_target_visit_48",
        "source_visit": 32,
        "target_visit": 48,
        "horizon": 16,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "observer-ablation__visit24-penultimate-to48-final",
        "axis_id": "observer_frame_ablation",
        "source_visit": 24,
        "target_visit": 48,
        "horizon": 24,
        "atlas_scope_expansion_eligible": False,
    },
]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _synthetic_package_payloads() -> dict[str, object]:
    binding = REAL_CONTRACT["aggregate_package_binding"]
    group_rows = []
    for index in range(26):
        vectors_final = {}
        scale_fit_final = {}
        for visit in CAPTURE_VISITS:
            base = round(0.1 * ((index % 7) + 1) + visit * 0.001, 6)
            vectors_final[str(visit)] = [
                base,
                round(base + 0.01, 6),
                round(base * 2.0, 6),
                round(base + 0.02, 6),
            ]
            scale_fit_final[str(visit)] = round(1.0 + visit / 100.0, 6)
        group_rows.append(
            {
                "schema_version": "sno.inkling2_group_metric_vectors.v1",
                "group_id": f"g4_v04__synthetic_group_{index:02d}",
                "family_component_id": f"synthetic_group_{index:02d}",
                "prompt_set_id": f"synthetic_group_{index:02d}",
                "role": ROLE_SEQUENCE[index],
                "is_negative_control": index % 2 == 1,
                "prompt_count": 10 + index,
                "unit_count": 5,
                "active_token_count": 100 + index,
                "pair_count": 10,
                "vectors": {"final": vectors_final},
                "scale_fit": {"final": scale_fit_final},
            }
        )
    plan = {
        "schema_version": "sno.inkling2_execution_plan.v1",
        "model_id": observer.MODEL_ID,
        "capture_visits": list(CAPTURE_VISITS),
        "timings": {"prompt_count": 741, "active_token_count": 12771},
        "determinism_check": {
            "checked": True,
            "passed": True,
            "max_absolute_difference": 0.0,
            "capture_visits": list(CAPTURE_VISITS),
        },
        "raw_payloads_persisted": False,
        "prompt_text_persisted": False,
        "hidden_states_persisted": False,
        "logits_persisted": False,
        "host": "Synthetic-Host.local",
        "python": "3.11.18",
        "platform": "Synthetic-platform-arm64",
        "protocol_id": binding["protocol_id"],
        "protocol_canonical_sha256": binding["protocol_canonical_sha256"],
        "protocol_file_sha256": binding["protocol_file_sha256"],
        "experiment_set_contract_id": binding["experiment_set_contract_id"],
        "experiment_set_contract_canonical_sha256": binding[
            "experiment_set_contract_canonical_sha256"
        ],
        "cells": [dict(cell) for cell in PLAN_CELLS],
    }
    g4_result = {
        "schema_version": "sno.inkling2_g4_nominal_result.v1",
        "metric_names": list(observer.FORMAL_V1_METRIC_NAMES),
        "tolerance": 0.5,
        "groups_within_tolerance": 4,
        "required_groups_within_tolerance": 4,
        "predictive_pass": True,
        "within_tolerance_pass": True,
        "coupled_family_permutation_pass": True,
        "confirmatory_pass": True,
        "evidence_class": "E2_EXACT_ROSTER_CONFIRMATORY_RESULT",
        "candidate": {
            "evaluation": {
                "macro_error": 0.39248446609602466,
                "max_group_error": 0.6040783580407806,
                "group_rmse": [0.14, 0.60, 0.37, 0.37, 0.27, 0.60],
            },
            "selected_penalty": 0.1,
        },
        "controls": {
            "same_cell_source_persistence": {"macro_error": 0.6205694835798851},
            "inkling2_training_mean": {"macro_error": 0.5394752046975088},
            "flat_feature_ablation": {
                "evaluation": {"macro_error": 0.5228897802656717}
            },
            "target_permutation_null": {
                "empirical_p_value": 0.000999000999000999
            },
            "coupled_family_block_permutation_B1000_seed_73021": {
                "empirical_p_value": 0.001998001998001998
            },
        },
        "structured_subgroup_macro_error": 0.5240028102154874,
        "control_subgroup_macro_error": 0.26096612197656177,
    }
    cell_results = []
    for index, cell in enumerate(PLAN_CELLS):
        is_ablation = cell["cell_id"].startswith("observer-ablation")
        cell_results.append(
            {
                "cell_id": cell["cell_id"],
                "axis_id": cell["axis_id"],
                "source_visit": cell["source_visit"],
                "target_visit": cell["target_visit"],
                "source_token_position": (
                    "penultimate_token" if is_ablation else "final_token"
                ),
                "target_token_position": "final_token",
                "classification": "candidate_fixed_map_neighbor",
                "candidate_error": {
                    "macro_error": round(0.30 + 0.01 * index, 6),
                    "max_group_error": round(0.45 + 0.01 * index, 6),
                    "group_rmse": [0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
                },
                "controls": {
                    "same_cell_source_persistence": {
                        "macro_error": round(0.58 + 0.01 * index, 6)
                    },
                    "inkling2_training_mean": {
                        "macro_error": round(0.71 + 0.01 * index, 6)
                    },
                    "flat_feature_ablation": {
                        "macro_error": round(1.14 + 0.01 * index, 6)
                    },
                    "coupled_family_block_permutation_B1000_seed_73021": {
                        "macro_error": round(0.66 + 0.01 * index, 6)
                    },
                },
                "cost": {
                    "shortcut_gain": round(0.46 - 0.001 * index, 6),
                    "measured_operational_savings": False,
                },
                "groups_within_tolerance": 4 if is_ablation else 6,
                "required_groups_within_tolerance": 4,
                "tolerance": 0.5,
                "atlas_scope_expansion_eligible": cell[
                    "atlas_scope_expansion_eligible"
                ],
                "predictive_gate_passed": True,
                "cost_gate_passed": True,
                "candidate_better_than_all_controls": True,
            }
        )
    g5_result = {
        "schema_version": "sno.inkling2_g5_localization_result.v1",
        "cell_count": 9,
        "every_cell_reported": True,
        "candidate_final_token_cell_count": 9,
        "scientific_candidate_found": True,
        "replication_opened": False,
        "classification_counts": {"candidate_fixed_map_neighbor": 9},
        "metric_names": list(observer.FORMAL_V1_METRIC_NAMES),
        "claim_classification": (
            "exact_opened_roster_inkling2_localization_result_no_fresh_prompt_"
            "scaling_allometry_mechanism_resonance_or_product_claim"
        ),
        "cell_results": cell_results,
    }
    summary = {
        "schema_version": "sno.inkling2_experiment_summary.v1",
        "package_id": binding["package_id"],
        "one_shot_run_id": binding["one_shot_run_id"],
        "authorization_consumed": True,
        "replication_opened": False,
        "retry_under_same_protocol_authorized": False,
        "evidence_stage": "E2",
        "g4_primary_macro_error": g4_result["candidate"]["evaluation"]["macro_error"],
        "g4_confirmatory_pass": g4_result["confirmatory_pass"],
        "g4_predictive_pass": g4_result["predictive_pass"],
        "candidate_final_token_cell_count": 9,
        "classification_counts": {"candidate_fixed_map_neighbor": 9},
        "claim_classification": (
            "exact_opened_roster_inkling2_localization_result_no_fresh_prompt_"
            "scaling_allometry_mechanism_resonance_or_product_claim"
        ),
        "scientific_candidate_found": True,
    }
    return {
        "plan": plan,
        "group_rows": group_rows,
        "g4_result": g4_result,
        "g5_result": g5_result,
        "summary": summary,
    }


def _write_synthetic_package(package_dir: Path) -> dict[str, object]:
    package_dir.mkdir(parents=True, exist_ok=True)
    payloads = _synthetic_package_payloads()
    _write_json(package_dir / AGGREGATE_PACKAGE_ROLES["plan"], payloads["plan"])
    jsonl_lines = [
        json.dumps(row, sort_keys=True) for row in payloads["group_rows"]
    ]
    (package_dir / AGGREGATE_PACKAGE_ROLES["group_metric_vectors"]).write_text(
        "\n".join(jsonl_lines) + "\n", encoding="utf-8"
    )
    _write_json(
        package_dir / AGGREGATE_PACKAGE_ROLES["g4_result"],
        payloads["g4_result"],
    )
    _write_json(
        package_dir / AGGREGATE_PACKAGE_ROLES["g5_result"],
        payloads["g5_result"],
    )
    _write_json(
        package_dir / AGGREGATE_PACKAGE_ROLES["summary"],
        payloads["summary"],
    )
    binding = REAL_CONTRACT["aggregate_package_binding"]
    artifacts = {}
    for role in ("plan", "group_metric_vectors", "g4_result", "g5_result", "summary"):
        name = AGGREGATE_PACKAGE_ROLES[role]
        path = package_dir / name
        artifacts[role] = {
            "path": name,
            "sha256": _file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
    manifest = {
        "schema_version": "sno.inkling2_experiment_manifest.v1",
        "package_id": binding["package_id"],
        "one_shot_run_id": binding["one_shot_run_id"],
        "protocol_id": binding["protocol_id"],
        "protocol_canonical_sha256": binding["protocol_canonical_sha256"],
        "experiment_set_contract_id": binding["experiment_set_contract_id"],
        "complete": True,
        "atomic_publish": True,
        "manifest_written_last": True,
        "authorization_consumed": True,
        "replication_opened": False,
        "retry_under_same_protocol_authorized": False,
        "record_count": 26,
        "cell_count": 9,
        "artifacts": artifacts,
    }
    _write_json(
        package_dir / AGGREGATE_PACKAGE_ROLES["manifest"], manifest
    )
    payloads["manifest"] = manifest
    return payloads


def _synthetic_contract(package_dir: Path) -> dict[str, object]:
    contract = deepcopy(REAL_CONTRACT)
    bindings = {}
    for role, name in AGGREGATE_PACKAGE_ROLES.items():
        path = package_dir / name
        bindings[role] = {
            "path": name,
            "sha256": _file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
    contract["aggregate_package_binding"]["package_file_bindings"] = bindings
    return contract


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    package_dir = tmp_path / "inkling2_package"
    payloads = _write_synthetic_package(package_dir)
    contract = _synthetic_contract(package_dir)
    monkeypatch.setattr(
        atlas, "CONTRACT_CANONICAL_SHA256", canonical_json_sha256(contract)
    )
    catalog = build_inkling2_model_catalog()
    aggregate = validate_inkling2_aggregate_package(package_dir, contract=contract)
    read_model = build_inkling2_model_atlas_read_model(
        catalog=catalog,
        aggregate_package=aggregate,
        contract=contract,
        created_at="2026-12-27T00:00:00Z",
    )
    return SimpleNamespace(
        package_dir=package_dir,
        contract=contract,
        catalog=catalog,
        aggregate=aggregate,
        read_model=read_model,
        payloads=payloads,
    )


def _write_valid_package(setup: SimpleNamespace, output_dir: Path) -> dict[str, object]:
    return write_inkling2_model_atlas_package(
        repo_root=REPO_ROOT,
        output_dir=output_dir,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        contract=setup.contract,
        created_at="2026-12-27T00:00:00Z",
    )


def test_contract_validates_and_is_fail_closed() -> None:
    validation = validate_inkling2_model_atlas_contract(REAL_CONTRACT)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["contract_id"] == CONTRACT_ID
    assert validation["canonical_sha256"] == CONTRACT_CANONICAL_SHA256
    assert validation["scientific_claim_ready"] is False
    assert REAL_CONTRACT["schema_version"] == CONTRACT_SCHEMA_VERSION
    assert REAL_CONTRACT["authority_state"] == "VIEW_ONLY"
    assert REAL_CONTRACT["scientific_claim_ready"] is False
    assert REAL_CONTRACT["raw_payloads_included"] is False
    assert REAL_CONTRACT["research_recomputation_allowed"] is False
    assert REAL_CONTRACT["live_model_connection_authorized"] is False
    assert REAL_CONTRACT["model_load_authorized"] is False

    mutated = deepcopy(REAL_CONTRACT)
    mutated["authority_state"] = "EXECUTE"
    mutated["scientific_claim_ready"] = True
    mutated["aggregate_package_binding"]["capture_visit_indices"] = [0]
    mutated["renderer_permissions"]["forbidden"] = [
        item
        for item in mutated["renderer_permissions"]["forbidden"]
        if item != "live_model_capture"
    ]
    drift = validate_inkling2_model_atlas_contract(mutated)

    assert drift["valid"] is False
    assert "invalid_contract_field:authority_state" in drift["errors"]
    assert "invalid_contract_field:scientific_claim_ready" in drift["errors"]
    assert (
        "invalid_contract_field:aggregate_package_binding.capture_visit_indices"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:renderer_permissions.forbidden" in drift["errors"]
    )
    assert "contract_canonical_digest_mismatch" in drift["errors"]


def test_aggregate_package_ingestion_validates_and_rejects_tamper(
    setup: SimpleNamespace, tmp_path: Path
) -> None:
    aggregate = setup.aggregate

    assert aggregate["valid"] is True
    assert aggregate["schema_version"] == "sno.inkling2_aggregate_package_ingestion.v1"
    assert aggregate["package_id"] == REAL_CONTRACT["aggregate_package_binding"]["package_id"]
    assert aggregate["one_shot_run_id"] == (
        REAL_CONTRACT["aggregate_package_binding"]["one_shot_run_id"]
    )
    assert aggregate["protocol_id"] == (
        REAL_CONTRACT["aggregate_package_binding"]["protocol_id"]
    )
    assert aggregate["capture_visit_indices"] == CAPTURE_VISITS
    assert aggregate["group_count"] == 26
    assert aggregate["cell_count"] == 9
    assert aggregate["research_recomputation_performed"] is False
    assert set(aggregate["payloads"]) == {
        "plan",
        "group_rows",
        "g4_result",
        "g5_result",
        "summary",
        "manifest",
    }
    assert set(aggregate["files"]) == set(AGGREGATE_PACKAGE_ROLES)
    for entry in aggregate["files"].values():
        assert len(entry["sha256"]) == 64
        assert entry["size_bytes"] > 0
        assert len(entry["canonical_sha256"]) == 64

    tampered_dir = tmp_path / "tampered"
    shutil.copytree(setup.package_dir, tampered_dir)
    plan_path = tampered_dir / AGGREGATE_PACKAGE_ROLES["plan"]
    plan = load_json_object(plan_path)
    plan["host"] = "Tampered-Host.local"
    _write_json(plan_path, plan)
    with pytest.raises(ValueError, match="file binding mismatch"):
        validate_inkling2_aggregate_package(tampered_dir, contract=setup.contract)

    missing_dir = tmp_path / "missing"
    shutil.copytree(setup.package_dir, missing_dir)
    (missing_dir / AGGREGATE_PACKAGE_ROLES["summary"]).unlink()
    with pytest.raises(ValueError, match="file set is not exact"):
        validate_inkling2_aggregate_package(missing_dir, contract=setup.contract)

    symlink_dir = tmp_path / "symlink"
    shutil.copytree(setup.package_dir, symlink_dir)
    target = tmp_path / "symlink_target.json"
    _write_json(target, {"unused": True})
    summary_path = symlink_dir / AGGREGATE_PACKAGE_ROLES["summary"]
    summary_path.unlink()
    summary_path.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        validate_inkling2_aggregate_package(symlink_dir, contract=setup.contract)


def test_read_model_maps_all_layers_and_visits(setup: SimpleNamespace) -> None:
    read_model = setup.read_model

    validation = validate_inkling2_model_atlas_read_model(
        read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["read_model_id"] == READ_MODEL_ID
    assert validation["layer_count"] == 24
    assert validation["visit_state_count"] == 49
    assert validation["captured_visit_count"] == 11
    assert validation["not_measured_visit_count"] == 38
    assert validation["g5_cell_count"] == 9
    assert validation["source_binding_count"] == 85
    assert validation["scientific_claim_ready"] is False
    assert validation["authority_state"] == "VIEW_ONLY"

    assert read_model["schema_version"] == READ_MODEL_SCHEMA_VERSION
    assert read_model["read_model_id"] == READ_MODEL_ID
    assert read_model["evidence_class"] == READ_MODEL_EVIDENCE_CLASS
    assert read_model["claim_classification"] == READ_MODEL_CLAIM_CLASSIFICATION
    assert read_model["authority_state"] == "VIEW_ONLY"
    assert read_model["scientific_claim_ready"] is False
    assert read_model["raw_payloads_included"] is False
    assert read_model["research_recomputation_performed"] is False
    assert read_model["contract_ref"]["canonical_sha256"] == canonical_json_sha256(
        setup.contract
    )
    assert read_model["catalog_ref"]["canonical_sha256"] == CATALOG_CANONICAL_SHA256
    assert read_model["catalog_ref"]["catalog_id"] == CATALOG_ID
    assert len(read_model["observer_frame"]["canonical_sha256"]) == 64
    assert read_model["observer_frame"]["canonical_sha256"] == canonical_json_sha256(
        {
            key: value
            for key, value in read_model["observer_frame"].items()
            if key != "canonical_sha256"
        }
    )

    layers = read_model["layers"]
    assert [layer["layer_index"] for layer in layers] == list(range(24))
    measured_layers = [
        layer["layer_index"]
        for layer in layers
        if layer["evidence_state"] == "MEASURED_AGGREGATE_PRESENT"
    ]
    assert measured_layers == [8, 12, 16, 20]
    for layer in layers:
        assert layer["source_binding_id"] == f"binding_layer_{layer['layer_index']:02d}"
        assert layer["evidence_state"] in {
            "MEASURED_AGGREGATE_PRESENT",
            "NOT_MEASURED",
        }
    assert layers[8]["measured_visit_indices"] == [8, 20, 32]
    assert layers[12]["measured_visit_indices"] == [12, 24, 36]
    assert layers[0]["measured_visit_indices"] == []
    assert layers[0]["evidence_state"] == "NOT_MEASURED"

    visits = read_model["visits"]
    assert [visit["visit_index"] for visit in visits] == list(range(49))
    captured = [
        visit["visit_index"]
        for visit in visits
        if visit["captured_in_aggregate_package"] is True
    ]
    assert captured == CAPTURE_VISITS
    for visit in visits:
        assert visit["source_binding_id"] == f"binding_visit_{visit['visit_index']:02d}"
        if visit["captured_in_aggregate_package"]:
            assert visit["evidence_state"] == "MEASURED_AGGREGATE_PRESENT"
            assert visit["captured_group_count"] == 26
        else:
            assert visit["evidence_state"] == "NOT_MEASURED"
            assert visit["captured_group_count"] is None
    for visit_index in (6, 18, 30):
        assert visits[visit_index]["identical_prelude_state"] is True
        assert visits[visit_index]["captured_in_aggregate_package"] is False
    assert visits[48]["block"] == "final_readout"
    assert visits[48]["layer_index"] is None
    assert visits[48]["captured_in_aggregate_package"] is True

    coverage = read_model["visit_coverage"]
    assert coverage["total_visit_state_count"] == 49
    assert coverage["captured_visit_indices"] == CAPTURE_VISITS
    assert coverage["captured_count"] == 11
    assert coverage["not_measured_count"] == 38
    assert coverage["identical_prelude_visit_indices"] == [6, 18, 30]
    assert coverage["captured_visit_count_includes_final_readout"] is True
    assert len(coverage["not_measured_visit_indices"]) == 38
    assert 48 not in coverage["not_measured_visit_indices"]
    assert 8 not in coverage["not_measured_visit_indices"]
    assert 6 in coverage["not_measured_visit_indices"]

    vectors = read_model["captured_visit_vectors"]
    assert [item["visit_index"] for item in vectors] == CAPTURE_VISITS
    assert all(item["group_count"] == 26 for item in vectors)
    assert all(item["metric_names"] == list(observer.FORMAL_V1_METRIC_NAMES) for item in vectors)
    assert all(
        [group["group_id"] for group in item["group_vectors"]]
        == sorted(group["group_id"] for group in item["group_vectors"])
        for item in vectors
    )
    # Vectors are copied verbatim from the stored aggregate rows.
    first_row = setup.payloads["group_rows"][0]
    first_vector = vectors[0]
    matching = [
        group
        for group in first_vector["group_vectors"]
        if group["group_id"] == first_row["group_id"]
    ]
    assert matching
    assert matching[0]["vector"] == first_row["vectors"]["final"]["8"]
    assert matching[0]["prompt_set_id"] == first_row["prompt_set_id"]
    assert matching[0]["role"] == first_row["role"]
    assert matching[0]["is_negative_control"] is first_row["is_negative_control"]


def test_read_model_carries_experiment_evidence(setup: SimpleNamespace) -> None:
    evidence = setup.read_model["experiment_evidence"]
    aggregate = evidence["aggregate_package"]
    payloads = setup.payloads

    assert aggregate["package_id"] == payloads["manifest"]["package_id"]
    assert aggregate["one_shot_run_id"] == payloads["manifest"]["one_shot_run_id"]
    assert aggregate["protocol_id"] == payloads["manifest"]["protocol_id"]
    assert aggregate["protocol_canonical_sha256"] == (
        payloads["manifest"]["protocol_canonical_sha256"]
    )
    assert aggregate["protocol_file_sha256"] == payloads["plan"]["protocol_file_sha256"]
    assert aggregate["experiment_set_contract_id"] == (
        payloads["manifest"]["experiment_set_contract_id"]
    )
    assert aggregate["experiment_set_contract_canonical_sha256"] == (
        payloads["plan"]["experiment_set_contract_canonical_sha256"]
    )
    assert aggregate["evidence_stage"] == "E2"
    assert aggregate["evidence_maturity"] == "EXPLORATORY_MODEL"
    assert aggregate["authorization_consumed"] is True
    assert aggregate["retry_under_same_protocol_authorized"] is False
    assert aggregate["replication_opened"] is False
    assert aggregate["opened_group_count"] == 26
    assert aggregate["sealed_replication_group_count"] == 4
    assert aggregate["sealed_replication_family"] == "letters"
    assert aggregate["role_counts"] == {
        "shortcut_training": 14,
        "shortcut_calibration": 6,
        "primary_evaluation": 6,
    }
    assert aggregate["capture_visit_indices"] == CAPTURE_VISITS
    assert aggregate["prompt_count"] == 741
    assert aggregate["active_token_count"] == 12771
    assert aggregate["determinism_max_absolute_difference"] == 0.0
    assert aggregate["host"] == payloads["plan"]["host"]
    assert aggregate["python"] == payloads["plan"]["python"]
    assert aggregate["platform"] == payloads["plan"]["platform"]
    assert aggregate["claim_classification"] == payloads["summary"]["claim_classification"]
    assert aggregate["source_package_path_outside_git"] == str(
        setup.package_dir.resolve()
    )
    assert aggregate["source_binding_id"] == "binding_aggregate_package"

    g4 = evidence["g4_nominal"]
    stored_g4 = payloads["g4_result"]
    assert g4["gate_id"] == "g4_nominal_visit24_to_visit48"
    assert g4["input_visit"] == 24
    assert g4["target_visit"] == 48
    assert g4["source_token_position"] == "final_token"
    assert g4["target_token_position"] == "final_token"
    assert g4["gate_outcome"] == "PASS"
    assert g4["tolerance"] == 0.5
    assert g4["candidate_macro_error"] == stored_g4["candidate"]["evaluation"]["macro_error"]
    assert g4["candidate_max_group_error"] == stored_g4["candidate"]["evaluation"]["max_group_error"]
    assert g4["groups_within_tolerance"] == 4
    assert g4["required_groups_within_tolerance"] == 4
    assert g4["claim_bearing_group_count"] == 6
    assert g4["predictive_pass"] is True
    assert g4["within_tolerance_pass"] is True
    assert g4["coupled_family_permutation_pass"] is True
    assert g4["confirmatory_pass"] is True
    assert g4["selected_penalty"] == stored_g4["candidate"]["selected_penalty"]
    assert g4["structured_subgroup_macro_error"] == stored_g4["structured_subgroup_macro_error"]
    assert g4["control_subgroup_macro_error"] == stored_g4["control_subgroup_macro_error"]
    assert g4["controls"]["same_cell_source_persistence_macro_error"] == (
        stored_g4["controls"]["same_cell_source_persistence"]["macro_error"]
    )
    assert g4["controls"]["inkling2_training_mean_macro_error"] == (
        stored_g4["controls"]["inkling2_training_mean"]["macro_error"]
    )
    assert g4["controls"]["flat_feature_ablation_macro_error"] == (
        stored_g4["controls"]["flat_feature_ablation"]["evaluation"]["macro_error"]
    )
    assert g4["controls"]["target_permutation_null_empirical_p_value"] == (
        stored_g4["controls"]["target_permutation_null"]["empirical_p_value"]
    )
    assert g4["controls"][
        "coupled_family_block_permutation_empirical_p_value"
    ] == (
        stored_g4["controls"]["coupled_family_block_permutation_B1000_seed_73021"][
            "empirical_p_value"
        ]
    )
    assert g4["source_binding_id"] == "binding_g4_nominal"

    cells = evidence["g5_cells"]
    assert len(cells) == 9
    plan_cells = {cell["cell_id"]: cell for cell in payloads["plan"]["cells"]}
    assert [cell["cell_id"] for cell in cells] == [
        cell["cell_id"] for cell in payloads["g5_result"]["cell_results"]
    ]
    for index, (cell, stored) in enumerate(
        zip(cells, payloads["g5_result"]["cell_results"])
    ):
        assert cell["cell_id"] == stored["cell_id"]
        assert cell["horizon"] == plan_cells[cell["cell_id"]]["horizon"]
        assert cell["source_visit"] == stored["source_visit"]
        assert cell["target_visit"] == stored["target_visit"]
        assert cell["classification"] == "candidate_fixed_map_neighbor"
        assert cell["gate_outcome"] == "PASS"
        assert cell["candidate_macro_error"] == stored["candidate_error"]["macro_error"]
        assert cell["candidate_max_group_error"] == stored["candidate_error"]["max_group_error"]
        assert cell["groups_within_tolerance"] == stored["groups_within_tolerance"]
        assert cell["required_groups_within_tolerance"] == 4
        assert cell["tolerance"] == 0.5
        assert cell["atlas_scope_expansion_eligible"] == stored["atlas_scope_expansion_eligible"]
        assert cell["predictive_gate_passed"] is True
        assert cell["cost_gate_passed"] is True
        assert cell["candidate_better_than_all_controls"] is True
        assert cell["shortcut_gain"] == stored["cost"]["shortcut_gain"]
        assert cell["measured_operational_savings"] is False
        assert cell["control_macro_errors"] == {
            "same_cell_source_persistence": stored["controls"][
                "same_cell_source_persistence"
            ]["macro_error"],
            "inkling2_training_mean": stored["controls"][
                "inkling2_training_mean"
            ]["macro_error"],
            "flat_feature_ablation": stored["controls"]["flat_feature_ablation"][
                "macro_error"
            ],
            "coupled_family_block_permutation_B1000_seed_73021": stored["controls"][
                "coupled_family_block_permutation_B1000_seed_73021"
            ]["macro_error"],
        }
        assert cell["source_binding_id"] == f"binding_g5_cell_{index:02d}"
    ablation = next(
        cell for cell in cells if cell["cell_id"].startswith("observer-ablation")
    )
    assert ablation["atlas_scope_expansion_eligible"] is False
    assert all(
        cell["atlas_scope_expansion_eligible"] is True
        for cell in cells
        if cell is not ablation
    )
    assert evidence["cell_count"] == 9
    assert evidence["candidate_final_token_cell_count"] == 9
    assert evidence["classification_counts"] == {"candidate_fixed_map_neighbor": 9}
    assert evidence["scientific_candidate_found"] is True
    assert evidence["every_cell_reported"] is True
    for field in (
        "atlas_admission_established",
        "fresh_prompt_generalization_established",
        "replication_established",
        "cross_model_transfer_established",
        "measured_operational_savings_established",
        "product_readiness_established",
    ):
        assert evidence[field] is False


def test_read_model_binds_every_source_binding(setup: SimpleNamespace) -> None:
    read_model = setup.read_model
    bindings = read_model["source_bindings"]
    binding_by_id = {
        binding["source_binding_id"]: binding for binding in bindings
    }
    required_fields = (
        "source_binding_id",
        "artifact_id",
        "canonical_sha256",
        "json_pointer",
        "observer_frame_id",
        "split_role",
        "evidence_class",
        "claim_classification",
        "rendered_fields",
    )

    assert len(bindings) == 85
    assert len(binding_by_id) == len(bindings)
    frame_id = read_model["observer_frame"]["observer_frame_id"]
    for binding in bindings:
        for field in required_fields:
            assert field in binding
        assert binding["split_role"] == "NOT_APPLICABLE"
        assert binding["observer_frame_id"] == frame_id
        assert len(binding["canonical_sha256"]) == 64
        assert isinstance(binding["rendered_fields"], list)
        assert binding["rendered_fields"]

    referenced = set()
    for layer in read_model["layers"]:
        referenced.add(layer["source_binding_id"])
    for visit in read_model["visits"]:
        referenced.add(visit["source_binding_id"])
    for item in read_model["captured_visit_vectors"]:
        referenced.add(item["source_binding_id"])
    for entry in read_model["failure_ledger"]:
        referenced.add(entry["source_binding_id"])
    evidence = read_model["experiment_evidence"]
    referenced.add(evidence["aggregate_package"]["source_binding_id"])
    referenced.add(evidence["g4_nominal"]["source_binding_id"])
    for cell in evidence["g5_cells"]:
        referenced.add(cell["source_binding_id"])
    assert referenced <= set(binding_by_id)

    artifact_digests = {
        artifact["artifact_id"]: artifact["canonical_sha256"]
        for artifact in read_model["source_artifacts"]
    }
    artifact_digests[CATALOG_ID] = CATALOG_CANONICAL_SHA256
    artifact_digests[CONTRACT_ID] = canonical_json_sha256(setup.contract)
    for binding in bindings:
        assert binding["artifact_id"] in artifact_digests
        assert binding["canonical_sha256"] == artifact_digests[binding["artifact_id"]]

    # Layer and visit bindings point at the catalog or the plan as declared.
    for layer in read_model["layers"]:
        binding = binding_by_id[layer["source_binding_id"]]
        assert binding["artifact_id"] == CATALOG_ID
        assert binding["json_pointer"] == f"/layers/{layer['layer_index']}"
    for visit in read_model["visits"]:
        binding = binding_by_id[visit["source_binding_id"]]
        if visit["captured_in_aggregate_package"]:
            assert binding["artifact_id"] == "inkling2_plan"
            assert binding["json_pointer"] == "/capture_visits"
            assert (
                binding["evidence_class"]
                == "INKLING2_AGGREGATE_ONLY_V2_CAPTURE_SCHEDULE"
            )
        else:
            assert binding["artifact_id"] == CATALOG_ID
            assert binding["json_pointer"] == f"/visits/{visit['visit_index']}"
    assert binding_by_id["binding_g4_nominal"]["artifact_id"] == "inkling2_g4_result"
    assert binding_by_id["binding_g4_nominal"]["json_pointer"] == "/confirmatory_pass"
    for index in range(9):
        binding = binding_by_id[f"binding_g5_cell_{index:02d}"]
        assert binding["artifact_id"] == "inkling2_g5_result"
        assert binding["json_pointer"] == f"/cell_results/{index}"
    assert binding_by_id["binding_aggregate_package"]["artifact_id"] == "inkling2_manifest"
    assert binding_by_id["binding_model_atlas_contract"]["artifact_id"] == CONTRACT_ID

    assert len(read_model["lineage_nodes"]) == 4
    assert len(read_model["lineage_edges"]) == 4
    assert len(read_model["source_artifacts"]) == 6
    assert [entry["role"] for entry in read_model["source_artifacts"]] == [
        "plan",
        "group_metric_vectors",
        "g4_result",
        "g5_result",
        "summary",
        "manifest",
    ]
    for artifact in read_model["source_artifacts"]:
        assert artifact["artifact_id"] == f"inkling2_{artifact['role']}"
        assert artifact["path"]
        assert len(artifact["sha256"]) == 64
        assert len(artifact["canonical_sha256"]) == 64


def test_read_model_rejects_prohibited_keys_and_mutations(
    setup: SimpleNamespace,
) -> None:
    base = setup.read_model

    def validate(mutated: dict[str, object]) -> dict[str, object]:
        return validate_inkling2_model_atlas_read_model(
            mutated,
            contract=setup.contract,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
        )

    prohibited_top = deepcopy(base)
    prohibited_top["hidden_states"] = []
    result = validate(prohibited_top)
    assert result["valid"] is False
    assert "prohibited_raw_key:$.hidden_states" in result["errors"]

    prohibited_nested = deepcopy(base)
    prohibited_nested["captured_visit_vectors"][0]["activations"] = []
    result = validate(prohibited_nested)
    assert result["valid"] is False
    assert (
        "prohibited_raw_key:$.captured_visit_vectors[0].activations"
        in result["errors"]
    )

    mutated_layer = deepcopy(base)
    mutated_layer["layers"][0]["evidence_state"] = "MEASURED_AGGREGATE_PRESENT"
    result = validate(mutated_layer)
    assert result["valid"] is False
    assert "read_model_not_exact_regeneration" in result["errors"]
    assert "read_model_section_mismatch:layers" in result["errors"]

    mutated_visit = deepcopy(base)
    mutated_visit["visits"][8]["captured_in_aggregate_package"] = False
    result = validate(mutated_visit)
    assert result["valid"] is False
    assert "read_model_not_exact_regeneration" in result["errors"]
    assert "read_model_section_mismatch:visits" in result["errors"]

    mutated_evidence = deepcopy(base)
    mutated_evidence["experiment_evidence"]["g4_nominal"][
        "candidate_macro_error"
    ] = 0.0
    result = validate(mutated_evidence)
    assert result["valid"] is False
    assert "read_model_not_exact_regeneration" in result["errors"]
    assert "read_model_section_mismatch:experiment_evidence" in result["errors"]

    mutated_authority = deepcopy(base)
    mutated_authority["authority_state"] = "EXECUTE"
    result = validate(mutated_authority)
    assert result["valid"] is False
    assert "invalid_read_model_field:authority_state" in result["errors"]

    mutated_binding = deepcopy(base)
    mutated_binding["source_bindings"][0]["canonical_sha256"] = "0" * 64
    result = validate(mutated_binding)
    assert result["valid"] is False
    assert "binding_digest_mismatch:binding_layer_00" in result["errors"]

    mutated_catalog = deepcopy(base)
    mutated_catalog["catalog_ref"]["canonical_sha256"] = "0" * 64
    result = validate(mutated_catalog)
    assert result["valid"] is False
    assert "catalog_ref_digest_mismatch" in result["errors"]


def test_html_contains_required_text_and_tables(setup: SimpleNamespace) -> None:
    read_model = setup.read_model
    content = render_inkling2_model_atlas_html(read_model)
    validation = validate_inkling2_model_atlas_html(
        content,
        read_model=read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["schema_version"] == HTML_VALIDATION_SCHEMA_VERSION
    assert validation["browser_network_access_required"] is False
    assert validation["scientific_claim_ready"] is False

    for token in REQUIRED_HTML_TEXT:
        assert token in content
    lowered = content.lower()
    for token in PROHIBITED_HTML_SUBSTRINGS:
        assert token not in lowered
    for key in setup.contract["prohibited_keys"]:
        assert f'"{key.lower()}"' not in lowered

    assert content == render_inkling2_model_atlas_html(read_model)
    assert content.count('class="visit-cell') == 49
    assert content.count('<tr class="visit-row"') == 49
    assert content.count('<tr class="layer-row') == 24
    assert content.count("Table equivalent") >= 4
    assert content.count('<tr class="vector-row">') == 11 * 26
    assert content.count("Not measured") >= 38
    assert "Inkling Model Atlas" in content
    assert "Neural Atlas · Inkling-2-Mini Model Atlas" in content
    assert "observer-ablation__visit24-penultimate-to48-final" in content
    assert "atlas-ineligible by design" in content
    assert "38 of 49 visit states are unmeasured" in content
    assert 'data-binding-id="binding_visit_08"' in content
    assert 'data-binding-id="binding_layer_00"' in content
    assert 'id="i-binding"' in content
    assert 'id="i-pointer"' in content
    assert "Content-Security-Policy" in content
    assert "prefers-reduced-motion" in content
    assert "@media print" in content
    # Embedded read model is escaped for safe script embedding and round-trips.
    marker = '<script type="application/json" id="read-model">'
    start = content.index(marker) + len(marker)
    end = content.index("</script>", start)
    embedded = content[start:end]
    assert "<" not in embedded
    assert ">" not in embedded
    assert embedded.count("&") == 0
    assert json.loads(embedded) == read_model


def test_html_validator_rejects_mutation(setup: SimpleNamespace) -> None:
    read_model = setup.read_model
    content = render_inkling2_model_atlas_html(read_model)

    mutated_text = content.replace(
        "No research recomputation", "Research recomputation enabled"
    )
    validation = validate_inkling2_model_atlas_html(
        mutated_text,
        read_model=read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
    )
    assert validation["valid"] is False
    assert "html_not_exact_regeneration" in validation["errors"]
    assert (
        "required_html_text_missing:No research recomputation"
        in validation["errors"]
    )

    mutated_prohibited = content.replace(
        "View only", "View only https://example.invalid"
    )
    validation = validate_inkling2_model_atlas_html(
        mutated_prohibited,
        read_model=read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
    )
    assert validation["valid"] is False
    assert "prohibited_html_substring:https://" in validation["errors"]

    mutated_key = content.replace("View only", 'View only "hidden_states"')
    validation = validate_inkling2_model_atlas_html(
        mutated_key,
        read_model=read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
    )
    assert validation["valid"] is False
    assert "prohibited_raw_key_rendered:hidden_states" in validation["errors"]

    mutated_model = deepcopy(read_model)
    mutated_model["authority_state"] = "EXECUTE"
    validation = validate_inkling2_model_atlas_html(
        content,
        read_model=mutated_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
    )
    assert validation["valid"] is False
    assert "read_model_invalid" in validation["errors"]


def test_package_writer_round_trips_and_is_deterministic(
    setup: SimpleNamespace, tmp_path: Path
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"

    manifest_first = _write_valid_package(setup, first)
    manifest_second = _write_valid_package(setup, second)

    assert {path.name for path in first.iterdir()} == set(PACKAGE_FILE_SET)
    assert {path.name for path in first.iterdir()} == {
        "index.html",
        READ_MODEL_FILE_NAME,
        "manifest.json",
        "validation.json",
    }
    assert {path.name: path.read_bytes() for path in first.iterdir()} == {
        path.name: path.read_bytes() for path in second.iterdir()
    }
    assert manifest_first == manifest_second
    assert manifest_first["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest_first["package_id"] == "neural_atlas_inkling2_model_atlas_package_v1"
    assert manifest_first["created_at"] == "2026-12-27T00:00:00Z"
    assert manifest_first["read_model_id"] == READ_MODEL_ID
    assert manifest_first["authority_state"] == "VIEW_ONLY"
    assert manifest_first["scientific_claim_ready"] is False
    assert manifest_first["raw_payloads_included"] is False
    assert [entry["role"] for entry in manifest_first["files"]] == [
        "read_model",
        "html",
        "validation",
    ]
    for entry in manifest_first["files"]:
        assert entry["sha256"] == _file_sha256(first / entry["path"])

    loaded = load_inkling2_model_atlas_package(
        repo_root=REPO_ROOT,
        package_dir=first,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        contract=setup.contract,
    )
    assert loaded == setup.read_model

    validation_receipt = load_json_object(first / "validation.json")
    assert validation_receipt["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert validation_receipt["valid"] is True
    assert validation_receipt["authority_state"] == "VIEW_ONLY"
    assert validation_receipt["scientific_claim_ready"] is False
    assert validation_receipt["created_at"] == "2026-12-27T00:00:00Z"
    assert validation_receipt["read_model_id"] == READ_MODEL_ID
    assert validation_receipt["read_model_validation"]["valid"] is True
    assert validation_receipt["html_validation"]["valid"] is True


def test_package_writer_refuses_repo_and_nonempty(
    setup: SimpleNamespace, tmp_path: Path
) -> None:
    repo_internal = REPO_ROOT / "generated-inkling2-model-atlas-test"
    with pytest.raises(RuntimeError, match="inside repo"):
        write_inkling2_model_atlas_package(
            repo_root=REPO_ROOT,
            output_dir=repo_internal,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            contract=setup.contract,
            created_at="2026-12-27T00:00:00Z",
        )
    assert not repo_internal.exists()

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "existing.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="absent or empty"):
        write_inkling2_model_atlas_package(
            repo_root=REPO_ROOT,
            output_dir=nonempty,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            contract=setup.contract,
            created_at="2026-12-27T00:00:00Z",
        )


def test_loader_rejects_extra_file_symlink_digest_tamper_and_stale_receipt(
    setup: SimpleNamespace, tmp_path: Path
) -> None:
    def load(package_dir: Path) -> dict[str, object]:
        return load_inkling2_model_atlas_package(
            repo_root=REPO_ROOT,
            package_dir=package_dir,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            contract=setup.contract,
        )

    extra_dir = tmp_path / "extra"
    _write_valid_package(setup, extra_dir)
    (extra_dir / "undeclared.txt").write_text("undeclared", encoding="utf-8")
    with pytest.raises(ValueError, match="file set mismatch"):
        load(extra_dir)

    symlink_dir = tmp_path / "symlink"
    _write_valid_package(setup, symlink_dir)
    target = tmp_path / "outside.html"
    target.write_text("<html></html>", encoding="utf-8")
    (symlink_dir / "index.html").unlink()
    (symlink_dir / "index.html").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        load(symlink_dir)

    digest_dir = tmp_path / "digest"
    _write_valid_package(setup, digest_dir)
    model_path = digest_dir / READ_MODEL_FILE_NAME
    model = load_json_object(model_path)
    model["authority_state"] = "EXECUTE"
    _write_json(model_path, model)
    with pytest.raises(ValueError, match="digest mismatch"):
        load(digest_dir)

    stale_dir = tmp_path / "stale"
    _write_valid_package(setup, stale_dir)
    validation_path = stale_dir / "validation.json"
    receipt = load_json_object(validation_path)
    receipt["created_at"] = "stale"
    _write_json(validation_path, receipt)
    manifest_path = stale_dir / "manifest.json"
    manifest = load_json_object(manifest_path)
    for entry in manifest["files"]:
        if entry["path"] == "validation.json":
            entry["sha256"] = _file_sha256(validation_path)
    _write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="receipt is stale"):
        load(stale_dir)

    identity_dir = tmp_path / "identity"
    _write_valid_package(setup, identity_dir)
    manifest_path = identity_dir / "manifest.json"
    manifest = load_json_object(manifest_path)
    manifest["package_id"] = "tampered-package-id"
    _write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="package id mismatch"):
        load(identity_dir)


def test_cli_main_and_validate_main(
    setup: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    temp_repo = tmp_path / "repo"
    contract_path = temp_repo / CONTRACT_PATH
    _write_json(contract_path, setup.contract)
    output_dir = tmp_path / "cli_output"

    exit_code = atlas.main(
        [
            "--repo-root",
            str(temp_repo),
            "--inkling2-package-dir",
            str(setup.package_dir),
            "--output-dir",
            str(output_dir),
            "--created-at",
            "2026-12-27T00:00:00Z",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    manifest = json.loads(captured.out)
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["created_at"] == "2026-12-27T00:00:00Z"
    assert manifest["read_model_id"] == READ_MODEL_ID
    assert {path.name for path in output_dir.iterdir()} == set(PACKAGE_FILE_SET)

    exit_code = atlas.validate_main(
        [
            "--repo-root",
            str(temp_repo),
            "--package-dir",
            str(output_dir),
            "--inkling2-package-dir",
            str(setup.package_dir),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["valid"] is True
    assert report["read_model_id"] == READ_MODEL_ID
    assert report["layer_count"] == 24
    assert report["visit_state_count"] == 49
    assert report["captured_visit_count"] == 11
    assert report["not_measured_visit_count"] == 38
    assert report["g5_cell_count"] == 9
    assert report["authority_state"] == "VIEW_ONLY"
    assert report["scientific_claim_ready"] is False


def test_cli_validates_real_catalog_and_capture_constants() -> None:
    catalog = build_inkling2_model_catalog()
    validation = validate_inkling2_model_catalog(catalog)

    assert validation["valid"] is True
    assert validation["canonical_sha256"] == CATALOG_CANONICAL_SHA256
    assert CAPTURE_INTERFACE_STATE == "FAIL_CLOSED_AWAITING_ONE_SHOT_AUTHORIZATION"
    assert CONTRACT_CANONICAL_SHA256 == (
        "528fa6bd20abe4a4f86035ecbacc69180daa019d56a4f7ccf7b2e8cd4b1adb65"
    )
