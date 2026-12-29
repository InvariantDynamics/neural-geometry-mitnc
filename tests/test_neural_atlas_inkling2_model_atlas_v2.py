from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import neural_geometry.neural_atlas_inkling2_model_atlas as v1
import neural_geometry.neural_atlas_inkling2_model_atlas_v2 as atlas
from neural_geometry import inkling2_model_atlas_capture_v2 as capture
from neural_geometry import inkling2_observer as observer
from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.inkling2_model_catalog import (
    CATALOG_CANONICAL_SHA256,
    CATALOG_ID,
    build_inkling2_model_catalog,
    validate_inkling2_model_catalog,
)
from neural_geometry.neural_atlas_inkling2_model_atlas_v2 import (
    CAPTURE_AUTHORIZATION_FLAG,
    CAPTURE_INTERFACE_STATE,
    CAPTURE_VISIT_INDICES,
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_ID,
    CONTRACT_PATH,
    CONTRACT_SCHEMA_VERSION,
    HTML_VALIDATION_SCHEMA_VERSION,
    IDENTICAL_PRELUDE_VISIT_INDICES,
    LOOP_CORE_LAYERS,
    LOOP_DYNAMICS_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    PACKAGE_FILE_SET,
    PROHIBITED_HTML_SUBSTRINGS,
    READ_MODEL_CLAIM_CLASSIFICATION,
    READ_MODEL_EVIDENCE_CLASS,
    READ_MODEL_FILE_NAME,
    READ_MODEL_ID,
    READ_MODEL_SCHEMA_VERSION,
    REQUIRED_HTML_TEXT,
    V2_EXPERIMENT_CAPTURE_VISIT_INDICES,
    VALIDATION_SCHEMA_VERSION,
    build_inkling2_model_atlas_v2_read_model,
    build_loop_dynamics_diagnostic,
    load_inkling2_capture_package,
    load_inkling2_model_atlas_v2_package,
    render_inkling2_model_atlas_v2_html,
    validate_inkling2_model_atlas_v2_contract,
    validate_inkling2_model_atlas_v2_html,
    validate_inkling2_model_atlas_v2_read_model,
    write_inkling2_model_atlas_v2_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_V1_CONTRACT = load_json_object(REPO_ROOT / v1.CONTRACT_PATH)
REAL_V2_CONTRACT = load_json_object(REPO_ROOT / CONTRACT_PATH)
CAPTURE_PROTOCOL_FILE = REPO_ROOT / capture.PROTOCOL_PATH
ROSTER_PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_mini_execution_protocol_v2.json"
)
REAL_ROSTER_PROTOCOL = load_json_object(REPO_ROOT / ROSTER_PROTOCOL_PATH)
CAPTURE_VISITS = [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]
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
EXPECTED_TOP_LEVEL_KEYS = {
    "schema_version",
    "read_model_id",
    "created_at",
    "product_name",
    "workspace_name",
    "surface_name",
    "subject_ref",
    "contract_ref",
    "catalog_ref",
    "evidence_class",
    "claim_classification",
    "authority_state",
    "scientific_claim_ready",
    "raw_payloads_included",
    "research_recomputation_performed",
    "observer_frame",
    "connection",
    "model_identity",
    "architecture",
    "storage_summary",
    "module_families",
    "global_components",
    "layers",
    "visits",
    "visit_coverage",
    "captured_visit_vectors",
    "loop_dynamics",
    "experiment_evidence",
    "lineage_nodes",
    "lineage_edges",
    "source_artifacts",
    "source_bindings",
    "failure_ledger",
    "blockers",
    "limitations",
    "state_summary",
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Real-format capture package produced by the guarded capture runner with a
# deterministic fake model.
# ---------------------------------------------------------------------------


def _frozen_config() -> dict:
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window_size": 1024,
            "rel_extent": 1024,
            "n_layers_per_attn_res_block": 6,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "is_varloop": False,
            },
        },
    }


def _fake_processor(*, text, padding, add_special_tokens):
    assert padding is False
    assert add_special_tokens is False
    rows = []
    for value in text:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        length = 3 + (len(value) % 4)
        rows.append([digest[i % len(digest)] % 251 for i in range(length)])
    return {"input_ids": np.asarray(rows, dtype=np.int64)}


class _FakeModel:
    """Deterministic fake model.

    Visit 0 returns the same hidden state for every prompt (all structure
    units are identical, mirroring the normalized final-token embedding), so
    every group must record an explicit abstention at visit 0. Visits 6, 18,
    and 30 share the identical prelude state.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.language_model = self._call

    def _call(self, input_ids, *, capture_layer_ids, return_hidden):
        assert return_hidden is True
        self.calls += 1
        ids = np.asarray(input_ids, dtype=np.int64)
        batch, length = ids.shape
        base_seed = int.from_bytes(
            hashlib.sha256(ids.tobytes()).digest()[:8], "little"
        )
        phase = float(base_seed % 9973 + 1)
        positions = np.arange(batch * length * 8, dtype=np.float64) / 8.0 + 1.0
        hidden_states = []
        for visit in [*capture_layer_ids, 48]:
            if visit == 0:
                values = np.ones(batch * length * 8, dtype=np.float64)
            else:
                offset = 6.0 if visit in (6, 18, 30) else float(visit + 1)
                values = np.sin(positions * phase + offset) + np.cos(
                    positions * (phase + 0.5) + offset * 0.25
                )
            hidden_states.append(
                values.reshape(batch, length, 8).astype(np.float32)
            )
        return SimpleNamespace(hidden_states=hidden_states)


def _fake_directory_validator(
    model_dir: Path, *, verify_digests: bool = True
) -> dict:
    return {
        "schema_version": "sno.inkling2_model_directory_validation.v1",
        "valid": True,
        "model_id": observer.MODEL_ID,
        "model_directory_outside_git": str(model_dir),
        "file_count": 15,
        "total_size_bytes": 16873811514,
        "digests_verified": verify_digests,
        "files": {},
    }


def _make_model_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "Inkling-2-Mini-oQ4e-mtp"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps(_frozen_config()), encoding="utf-8"
    )
    return model_dir


def _make_args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        repo_root=REPO_ROOT,
        protocol=CAPTURE_PROTOCOL_FILE,
        model_dir=_make_model_dir(tmp_path),
        output_dir=tmp_path / "outside" / "package",
        attempt_receipt=tmp_path / "outside" / "attempt-receipt.json",
        failure_receipt=tmp_path / "outside" / "failure-receipt.json",
        authorize_inkling2_model_atlas_capture_one_shot_v2=True,
    )


def _read_capture_rows(package_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (package_dir / capture.PACKAGE_ROLES["visit_vectors"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="module")
def capture_package_dir(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("capture")
    args = _make_args(base)
    fake_model = _FakeModel()
    validation = capture.run_capture_v2(
        args,
        model_loader=lambda _: (fake_model, _fake_processor),
        state_converter=lambda state: state,
        input_converter=lambda array: array,
        model_directory_validator=_fake_directory_validator,
    )
    assert validation["valid"] is True
    assert validation["capture_complete"] is True
    assert validation["group_count"] == 26
    assert validation["visit_state_count"] == 49
    assert args.output_dir.is_dir()
    return args.output_dir


# ---------------------------------------------------------------------------
# Synthetic v2 experiment package using the real roster identities and the
# capture package's vectors at the 11 overlap visits.
# ---------------------------------------------------------------------------


def _synthetic_v2_payloads(capture_rows: list[dict]) -> dict[str, object]:
    binding = REAL_V2_CONTRACT["aggregate_package_binding"]
    capture_by_group = {str(row["group_id"]): row for row in capture_rows}
    group_rows = []
    for index, roster_row in enumerate(REAL_ROSTER_PROTOCOL["prompt_roster"]):
        group_id = str(roster_row["group_id"])
        capture_row = capture_by_group[group_id]
        vectors_final = {}
        scale_fit_final = {}
        for visit in V2_EXPERIMENT_CAPTURE_VISIT_INDICES:
            vectors_final[str(visit)] = list(
                capture_row["vectors"][str(visit)]
            )
            scale_fit_final[str(visit)] = round(1.0 + visit / 100.0, 6)
        group_rows.append(
            {
                "schema_version": "sno.inkling2_group_metric_vectors.v1",
                "group_id": group_id,
                "family_component_id": str(roster_row["family_component_id"]),
                "prompt_set_id": str(roster_row["prompt_set_id"]),
                "role": str(roster_row["role"]),
                "is_negative_control": bool(
                    roster_row["is_negative_control"]
                ),
                "prompt_count": int(roster_row["prompt_count"]),
                "unit_count": int(roster_row["unit_count"]),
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
            "same_cell_source_persistence": {
                "macro_error": 0.6205694835798851
            },
            "inkling2_training_mean": {
                "macro_error": 0.5394752046975088
            },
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
        "g4_primary_macro_error": g4_result["candidate"]["evaluation"][
            "macro_error"
        ],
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


def _write_synthetic_v2_package(
    package_dir: Path, capture_rows: list[dict]
) -> dict[str, object]:
    package_dir.mkdir(parents=True, exist_ok=True)
    payloads = _synthetic_v2_payloads(capture_rows)
    roles = v1.AGGREGATE_PACKAGE_ROLES
    _write_json(package_dir / roles["plan"], payloads["plan"])
    (package_dir / roles["group_metric_vectors"]).write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in payloads["group_rows"])
        + "\n",
        encoding="utf-8",
    )
    _write_json(package_dir / roles["g4_result"], payloads["g4_result"])
    _write_json(package_dir / roles["g5_result"], payloads["g5_result"])
    _write_json(package_dir / roles["summary"], payloads["summary"])
    binding = REAL_V2_CONTRACT["aggregate_package_binding"]
    artifacts = {}
    for role in (
        "plan",
        "group_metric_vectors",
        "g4_result",
        "g5_result",
        "summary",
    ):
        name = roles[role]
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
    _write_json(package_dir / roles["manifest"], manifest)
    payloads["manifest"] = manifest
    return payloads


def _with_package_bindings(
    contract: dict, package_dir: Path
) -> dict[str, object]:
    updated = copy.deepcopy(contract)
    bindings = {}
    for role, name in v1.AGGREGATE_PACKAGE_ROLES.items():
        path = package_dir / name
        bindings[role] = {
            "path": name,
            "sha256": _file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
    updated["aggregate_package_binding"]["package_file_bindings"] = bindings
    return updated


@pytest.fixture
def setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_package_dir: Path,
) -> SimpleNamespace:
    capture_rows = _read_capture_rows(capture_package_dir)
    aggregate_dir = tmp_path / "inkling2_package"
    payloads = _write_synthetic_v2_package(aggregate_dir, capture_rows)
    v1_contract = _with_package_bindings(REAL_V1_CONTRACT, aggregate_dir)
    v2_contract = _with_package_bindings(REAL_V2_CONTRACT, aggregate_dir)
    monkeypatch.setattr(
        v1, "CONTRACT_CANONICAL_SHA256", canonical_json_sha256(v1_contract)
    )
    monkeypatch.setattr(
        atlas, "CONTRACT_CANONICAL_SHA256", canonical_json_sha256(v2_contract)
    )

    temp_repo = tmp_path / "repo"
    _write_json(temp_repo / v1.CONTRACT_PATH, v1_contract)
    _write_json(temp_repo / atlas.CONTRACT_PATH, v2_contract)
    capture_protocol_target = temp_repo / capture.PROTOCOL_PATH
    capture_protocol_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CAPTURE_PROTOCOL_FILE, capture_protocol_target)
    roster_protocol_target = temp_repo / ROSTER_PROTOCOL_PATH
    roster_protocol_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO_ROOT / ROSTER_PROTOCOL_PATH, roster_protocol_target)

    catalog = build_inkling2_model_catalog()
    aggregate = v1.validate_inkling2_aggregate_package(
        aggregate_dir, contract=v1_contract
    )
    capture_package = load_inkling2_capture_package(
        package_dir=capture_package_dir, repo_root=REPO_ROOT
    )
    read_model = build_inkling2_model_atlas_v2_read_model(
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture_package,
        contract=v2_contract,
        created_at="2026-12-27T00:00:00Z",
    )
    return SimpleNamespace(
        tmp_path=tmp_path,
        capture_package_dir=capture_package_dir,
        capture_package=capture_package,
        capture_rows=capture_rows,
        aggregate_dir=aggregate_dir,
        aggregate=aggregate,
        v1_contract=v1_contract,
        contract=v2_contract,
        catalog=catalog,
        read_model=read_model,
        payloads=payloads,
        temp_repo=temp_repo,
    )


def _write_valid_package(
    setup: SimpleNamespace, output_dir: Path
) -> dict[str, object]:
    return write_inkling2_model_atlas_v2_package(
        repo_root=REPO_ROOT,
        output_dir=output_dir,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
        contract=setup.contract,
        created_at="2026-12-27T00:00:00Z",
    )


# ---------------------------------------------------------------------------
# Contract validation
# ---------------------------------------------------------------------------


def test_v2_contract_validates_and_is_fail_closed() -> None:
    validation = validate_inkling2_model_atlas_v2_contract(REAL_V2_CONTRACT)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["schema_version"] == (
        "sno.neural_atlas_inkling2_model_atlas_contract_validation.v2"
    )
    assert validation["contract_id"] == CONTRACT_ID
    assert validation["canonical_sha256"] == CONTRACT_CANONICAL_SHA256
    assert REAL_V2_CONTRACT["schema_version"] == CONTRACT_SCHEMA_VERSION
    assert REAL_V2_CONTRACT["contract_id"] == CONTRACT_ID
    assert REAL_V2_CONTRACT["read_model_schema_version"] == (
        READ_MODEL_SCHEMA_VERSION
    )
    assert REAL_V2_CONTRACT["read_model_id"] == READ_MODEL_ID
    assert REAL_V2_CONTRACT["authority_state"] == "VIEW_ONLY"
    assert REAL_V2_CONTRACT["scientific_claim_ready"] is False
    assert REAL_V2_CONTRACT["raw_payloads_included"] is False
    assert REAL_V2_CONTRACT["research_recomputation_allowed"] is False
    assert REAL_V2_CONTRACT["live_model_connection_authorized"] is False
    assert REAL_V2_CONTRACT["model_load_authorized"] is False
    assert REAL_V2_CONTRACT["derived_diagnostics_allowed"] == [
        "loop_dynamics_from_stored_visit_vectors"
    ]
    assert CAPTURE_INTERFACE_STATE == (
        "ONE_SHOT_AUTHORIZATION_CONSUMED_AGGREGATE_PACKAGE_PRESENT"
    )
    assert CAPTURE_AUTHORIZATION_FLAG == (
        "--authorize-inkling2-model-atlas-capture-one-shot-v2"
    )
    assert CAPTURE_VISIT_INDICES == tuple(range(49))
    assert LOOP_CORE_LAYERS == tuple(range(6, 18))
    assert IDENTICAL_PRELUDE_VISIT_INDICES == (6, 18, 30)
    assert V2_EXPERIMENT_CAPTURE_VISIT_INDICES == tuple(CAPTURE_VISITS)
    assert CONTRACT_CANONICAL_SHA256 == (
        "5a4a25614d628a75efb0350ad99c5a69dd4bcbe7e36539407bb32be77493e7fd"
    )

    mutated = deepcopy(REAL_V2_CONTRACT)
    mutated["authority_state"] = "EXECUTE"
    mutated["scientific_claim_ready"] = True
    mutated["raw_payloads_included"] = True
    mutated["research_recomputation_allowed"] = True
    mutated["derived_diagnostics_allowed"] = ["anything"]
    mutated["live_model_connection_authorized"] = True
    mutated["model_load_authorized"] = True
    mutated["aggregate_package_binding"]["capture_visit_indices"] = [0]
    mutated["capture_package_binding"]["capture_visit_indices"] = [0]
    mutated["capture_package_binding"]["authorization_consumed"] = False
    mutated["loop_dynamics_binding"]["gate_effect"] = "gate_changes"
    mutated["loop_dynamics_binding"]["claim_upgrade"] = True
    mutated["renderer_permissions"]["forbidden"] = [
        item
        for item in mutated["renderer_permissions"]["forbidden"]
        if item != "loop_dynamics_recomputation"
    ]
    mutated["model_binding"]["hidden_size"] = 1
    mutated["catalog_canonical_sha256"] = "0" * 64
    mutated["required_visit_fields"] = []
    mutated["prohibited_keys"] = ["prompt_text"]
    drift = validate_inkling2_model_atlas_v2_contract(mutated)

    assert drift["valid"] is False
    assert "invalid_contract_field:authority_state" in drift["errors"]
    assert "invalid_contract_field:scientific_claim_ready" in drift["errors"]
    assert "invalid_contract_field:raw_payloads_included" in drift["errors"]
    assert (
        "invalid_contract_field:research_recomputation_allowed"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:derived_diagnostics_allowed" in drift["errors"]
    )
    assert (
        "invalid_contract_field:live_model_connection_authorized"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:model_load_authorized" in drift["errors"]
    )
    assert (
        "invalid_contract_field:aggregate_package_binding.capture_visit_indices"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:capture_package_binding.capture_visit_indices"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:capture_package_binding.authorization_consumed"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:loop_dynamics_binding.gate_effect"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:loop_dynamics_binding.claim_upgrade"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:renderer_permissions.forbidden"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:model_binding.hidden_size" in drift["errors"]
    )
    assert "catalog_canonical_digest_mismatch" in drift["errors"]
    assert "invalid_contract_field:required_visit_fields" in drift["errors"]
    assert "invalid_contract_field:prohibited_keys" in drift["errors"]
    assert "contract_canonical_digest_mismatch" in drift["errors"]


def test_v2_contract_rejects_individual_field_tampering() -> None:
    single_field_mutations = [
        lambda c: c.__setitem__("schema_version", "tampered"),
        lambda c: c.__setitem__("contract_id", "tampered"),
        lambda c: c.__setitem__("read_model_schema_version", "tampered"),
        lambda c: c.__setitem__("read_model_id", "tampered"),
        lambda c: c.__setitem__("manifest_schema_version", "tampered"),
        lambda c: c.__setitem__("validation_schema_version", "tampered"),
        lambda c: c.__setitem__("catalog_id", "tampered"),
        lambda c: c.__setitem__("catalog_schema_version", "tampered"),
        lambda c: c.__setitem__("expected_total_visit_state_count", 48),
        lambda c: c.__setitem__(
            "visit_level_evidence_state_policy", "tampered"
        ),
        lambda c: c.__setitem__("expected_not_measured_visit_count", 38),
        lambda c: c.__setitem__(
            "expected_v2_experiment_overlap_visit_count", 1
        ),
        lambda c: c["aggregate_package_binding"].__setitem__(
            "role_counts", {"shortcut_training": 26}
        ),
        lambda c: c["aggregate_package_binding"].__setitem__(
            "retry_under_same_protocol_authorized", True
        ),
        lambda c: c["aggregate_package_binding"][
            "package_file_bindings"
        ]["plan"].__setitem__("sha256", "not-a-digest"),
        lambda c: c["capture_package_binding"].__setitem__(
            "visit_state_count", 11
        ),
        lambda c: c["capture_package_binding"].__setitem__(
            "protocol_file_sha256", "0" * 64
        ),
        lambda c: c["capture_package_binding"].__setitem__(
            "atlas_admission_established", True
        ),
        lambda c: c["loop_dynamics_binding"].__setitem__(
            "diagnostic_only", False
        ),
        lambda c: c["loop_dynamics_binding"].__setitem__(
            "vector_distance", "euclidean"
        ),
        lambda c: c["loop_dynamics_binding"].__setitem__(
            "transition_pairs", [[0, 1]]
        ),
        lambda c: c["renderer_permissions"]["forbidden"].remove(
            "research_execution"
        ),
        lambda c: c["renderer_permissions"]["forbidden"].remove(
            "retry_authorization"
        ),
        lambda c: c["renderer_permissions"]["forbidden"].remove(
            "live_model_capture"
        ),
        lambda c: c.__setitem__("claims_not_supported", []),
        lambda c: c.__setitem__("claim_boundary", "  "),
        lambda c: c.__setitem__("package_file_set", ["index.html"]),
        lambda c: c.__setitem__("package_roles", {}),
    ]
    for mutate in single_field_mutations:
        mutated = deepcopy(REAL_V2_CONTRACT)
        mutate(mutated)
        report = validate_inkling2_model_atlas_v2_contract(mutated)
        assert report["valid"] is False, mutated
        assert "contract_canonical_digest_mismatch" in report["errors"]


# ---------------------------------------------------------------------------
# Capture package ingestion
# ---------------------------------------------------------------------------


def test_capture_package_loader_returns_all_49_visits(
    setup: SimpleNamespace,
) -> None:
    loaded = setup.capture_package

    assert loaded["schema_version"] == (
        "sno.inkling2_model_atlas_capture_ingestion.v1"
    )
    assert loaded["valid"] is True
    assert loaded["package_dir"] == str(setup.capture_package_dir.resolve())
    assert loaded["package_id"].startswith("inkling2-model-atlas-capture-")
    assert loaded["one_shot_run_id"] == capture.RESERVED_RUN_ID
    assert loaded["protocol_id"] == capture.PROTOCOL_ID
    assert loaded["protocol_canonical_sha256"] == (
        capture.PROTOCOL_CANONICAL_SHA256
    )
    assert loaded["visit_state_count"] == 49
    assert loaded["group_count"] == 26
    assert loaded["validation_report"]["valid"] is True
    assert set(loaded["payloads"]) == {
        "plan",
        "visit_rows",
        "summary",
        "manifest",
    }
    assert len(loaded["payloads"]["visit_rows"]) == 26
    assert set(loaded["files"]) == {
        "plan",
        "visit_vectors",
        "summary",
        "manifest",
    }
    for role, entry in loaded["files"].items():
        assert entry["file_name"] == capture.PACKAGE_ROLES[role]
        assert Path(entry["path"]).is_absolute()
        assert Path(entry["path"]).is_file()
        assert len(entry["sha256"]) == 64
        assert entry["size_bytes"] > 0
        assert len(entry["canonical_sha256"]) == 64
        assert entry["sha256"] == _file_sha256(Path(entry["path"]))

    rows = loaded["payloads"]["visit_rows"]
    assert {str(row["group_id"]) for row in rows} == {
        str(row["group_id"]) for row in REAL_ROSTER_PROTOCOL["prompt_roster"]
    }
    for row in rows:
        assert row["observed_visit_indices"] == list(range(49))
        assert set(row["vectors"]) == {str(visit) for visit in range(49)}
        assert set(row["vector_status"]) == {
            str(visit) for visit in range(49)
        }
        assert len(row["vectors"]) == 49
        assert row["vector_status"]["0"] == (
            capture.VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
        )
        assert row["vectors"]["0"] is None
        assert row["scale_fit"]["0"] is None
        assert row["measured_visit_count"] == 48
        assert row["abstained_visit_count"] == 1
        assert row["vectors"]["6"] == row["vectors"]["18"]
        assert row["vectors"]["18"] == row["vectors"]["30"]
        assert row["vectors"]["8"] != row["vectors"]["20"]
        assert row["vectors"]["20"] != row["vectors"]["32"]


def test_capture_package_tamper_rejected(setup: SimpleNamespace) -> None:
    valid_package = setup.capture_package_dir

    vector_tamper = setup.tmp_path / "capture-vector-tamper"
    shutil.copytree(valid_package, vector_tamper)
    rows = _read_capture_rows(vector_tamper)
    rows[0]["vectors"]["1"][0] = float(rows[0]["vectors"]["1"][0]) + 0.5
    (vector_tamper / capture.PACKAGE_ROLES["visit_vectors"]).write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_inkling2_capture_package(
            package_dir=vector_tamper, repo_root=REPO_ROOT
        )
    with pytest.raises(ValueError):
        capture.validate_capture_package_v2(
            package_dir=vector_tamper,
            protocol_path=CAPTURE_PROTOCOL_FILE,
            repo_root=REPO_ROOT,
        )

    extra_file = setup.tmp_path / "capture-extra-file"
    shutil.copytree(valid_package, extra_file)
    (extra_file / "extra.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError):
        load_inkling2_capture_package(
            package_dir=extra_file, repo_root=REPO_ROOT
        )

    manifest_tamper = setup.tmp_path / "capture-manifest-tamper"
    shutil.copytree(valid_package, manifest_tamper)
    manifest_path = manifest_tamper / capture.PACKAGE_ROLES["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["plan"]["sha256"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_inkling2_capture_package(
            package_dir=manifest_tamper, repo_root=REPO_ROOT
        )


# ---------------------------------------------------------------------------
# Loop dynamics diagnostic
# ---------------------------------------------------------------------------


def test_loop_dynamics_diagnostic_from_capture(
    setup: SimpleNamespace,
) -> None:
    diagnostic = build_loop_dynamics_diagnostic(
        catalog=setup.catalog, capture_package=setup.capture_package
    )

    assert diagnostic["schema_version"] == LOOP_DYNAMICS_SCHEMA_VERSION
    assert diagnostic["diagnostic_only"] is True
    assert diagnostic["claim_upgrade"] is False
    assert diagnostic["gate_effect"] == "none"
    assert diagnostic["computed_from"] == (
        "full_model_capture_package_stored_formal_v1_vectors"
    )
    assert diagnostic["metric_names"] == list(
        observer.FORMAL_V1_METRIC_NAMES
    )
    assert diagnostic["vector_distance"] == (
        "root_mean_square_over_four_formal_v1_components_without_normalization"
    )
    assert diagnostic["group_count"] == 26
    assert diagnostic["loop_core_layer_ids"] == list(range(6, 18))
    assert diagnostic["source_binding_id"] == "binding_loop_dynamics"
    assert len(diagnostic["limitations"]) == 2
    assert all(
        isinstance(item, str) and item for item in diagnostic["limitations"]
    )
    assert "not a convergence theorem" in diagnostic["limitations"][0]

    transitions = diagnostic["layer_transitions"]
    assert len(transitions) == 12
    assert [entry["layer_index"] for entry in transitions] == list(range(6, 18))
    for entry in transitions:
        layer = entry["layer_index"]
        assert entry["visit_by_pass"] == {
            "0": layer,
            "1": layer + 12,
            "2": layer + 24,
        }
        assert entry["measured_pass_count"] == 3
        pass_transitions = entry["pass_transitions"]
        assert [
            (item["from_pass"], item["to_pass"])
            for item in pass_transitions
        ] == [(0, 1), (1, 2), (0, 2)]
        for item in pass_transitions:
            assert item["from_visit"] == entry["visit_by_pass"][
                str(item["from_pass"])
            ]
            assert item["to_visit"] == entry["visit_by_pass"][
                str(item["to_pass"])
            ]
            assert item["status"] == "MEASURED"
            assert item["group_count"] == 26
            assert item["usable_group_count"] == 26
            assert item["excluded_group_count"] == 0
            assert len(item["group_vector_rmse"]) == 26
            assert all(math.isfinite(v) for v in item["group_vector_rmse"])
            assert item["mean_vector_rmse"] == pytest.approx(
                sum(item["group_vector_rmse"]) / 26
            )
            assert item["max_vector_rmse"] == max(item["group_vector_rmse"])
            assert math.isfinite(item["mean_vector_rmse"])
            assert math.isfinite(item["max_vector_rmse"])
            assert set(item["per_metric_mean_absolute_delta"]) == set(
                observer.FORMAL_V1_METRIC_NAMES
            )
            assert set(item["per_metric_max_absolute_delta"]) == set(
                observer.FORMAL_V1_METRIC_NAMES
            )
            assert all(
                math.isfinite(v)
                for v in item["per_metric_mean_absolute_delta"].values()
            )
            assert all(
                math.isfinite(v)
                for v in item["per_metric_max_absolute_delta"].values()
            )
            assert item["identical_group_count"] == sum(
                1 for v in item["group_vector_rmse"] if v == 0.0
            )
            assert item["zero_delta"] is (
                item["max_vector_rmse"] == 0.0
            )

    # Layer 6 transitions are visit 6 -> 18 -> 30, the identical prelude state.
    layer6 = transitions[0]
    assert layer6["layer_index"] == 6
    for item in layer6["pass_transitions"]:
        assert item["zero_delta"] is True
        assert item["max_vector_rmse"] == 0.0
        assert item["mean_vector_rmse"] == 0.0
        assert item["identical_group_count"] == 26
        assert all(v == 0.0 for v in item["group_vector_rmse"])
        assert all(
            v == 0.0
            for v in item["per_metric_mean_absolute_delta"].values()
        )
        assert all(
            v == 0.0
            for v in item["per_metric_max_absolute_delta"].values()
        )

    # Layer 8 transitions are visits 8 -> 20 -> 32, which differ.
    layer8 = transitions[2]
    assert layer8["layer_index"] == 8
    for item in layer8["pass_transitions"]:
        assert item["zero_delta"] is False
        assert item["max_vector_rmse"] > 0.0
        assert item["identical_group_count"] == 0

    prelude_check = diagnostic["identical_prelude_check"]
    assert prelude_check["status"] == "MEASURED"
    assert prelude_check["visit_indices"] == [6, 18, 30]
    assert prelude_check["group_count"] == 26
    assert prelude_check["excluded_group_count"] == 0
    assert len(prelude_check["group_max_absolute_difference"]) == 26
    assert all(
        value == 0.0
        for value in prelude_check["group_max_absolute_difference"]
    )
    assert prelude_check["max_absolute_difference"] == 0.0
    assert prelude_check["identical"] is True
    assert "identical prelude state" in prelude_check["note"]


def test_loop_dynamics_handles_mixed_abstention(
    setup: SimpleNamespace,
) -> None:
    mutated = deepcopy(setup.capture_package)
    rows = sorted(
        mutated["payloads"]["visit_rows"], key=lambda row: row["group_id"]
    )
    for row in rows[:10]:
        row["vector_status"]["6"] = (
            capture.VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
        )
        row["vectors"]["6"] = None
        row["scale_fit"]["6"] = None
    diagnostic = build_loop_dynamics_diagnostic(
        catalog=setup.catalog, capture_package=mutated
    )
    layer6 = diagnostic["layer_transitions"][0]
    assert layer6["layer_index"] == 6
    transition_12 = layer6["pass_transitions"][0]
    assert transition_12["status"] == "MEASURED"
    assert transition_12["group_count"] == 26
    assert transition_12["usable_group_count"] == 16
    assert transition_12["excluded_group_count"] == 10
    assert len(transition_12["group_vector_rmse"]) == 16
    transition_02 = layer6["pass_transitions"][2]
    assert transition_02["usable_group_count"] == 16
    # Layers whose trips are all measured are unaffected.
    layer8 = diagnostic["layer_transitions"][2]
    assert layer8["pass_transitions"][0]["usable_group_count"] == 26

    mutated_all = deepcopy(setup.capture_package)
    for row in mutated_all["payloads"]["visit_rows"]:
        for visit in (6, 18, 30):
            row["vector_status"][str(visit)] = (
                capture.VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
            )
            row["vectors"][str(visit)] = None
            row["scale_fit"][str(visit)] = None
    diagnostic_all = build_loop_dynamics_diagnostic(
        catalog=setup.catalog, capture_package=mutated_all
    )
    for transition in diagnostic_all["layer_transitions"][0][
        "pass_transitions"
    ]:
        assert transition["status"] == "ABSTAIN_NO_MEASURED_GROUP_PAIR"
        assert transition["usable_group_count"] == 0
        assert transition["excluded_group_count"] == 26
        assert transition["group_vector_rmse"] == []
        assert transition["mean_vector_rmse"] is None
        assert transition["max_vector_rmse"] is None
        assert transition["per_metric_mean_absolute_delta"] == {}
        assert transition["per_metric_max_absolute_delta"] == {}
        assert transition["identical_group_count"] == 0
        assert transition["zero_delta"] is False
    prelude = diagnostic_all["identical_prelude_check"]
    assert prelude["status"] == "ABSTAIN_NO_MEASURED_GROUP_PAIR"
    assert prelude["group_count"] == 0
    assert prelude["excluded_group_count"] == 26
    assert prelude["group_max_absolute_difference"] == []
    assert prelude["max_absolute_difference"] is None
    assert prelude["identical"] is False


# ---------------------------------------------------------------------------
# Read model
# ---------------------------------------------------------------------------


def test_read_model_maps_all_layers_and_visits(
    setup: SimpleNamespace,
) -> None:
    read_model = setup.read_model
    validation = validate_inkling2_model_atlas_v2_read_model(
        read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert validation["read_model_id"] == READ_MODEL_ID
    assert validation["layer_count"] == 24
    assert validation["visit_state_count"] == 49
    assert validation["captured_visit_count"] == 49
    assert validation["not_measured_visit_count"] == 0
    assert validation["g5_cell_count"] == 9
    assert validation["loop_core_layer_count"] == 12
    assert validation["identical_prelude_identical"] is True
    assert validation["source_binding_count"] == 87
    assert validation["authority_state"] == "VIEW_ONLY"
    assert validation["scientific_claim_ready"] is False

    assert set(read_model) == EXPECTED_TOP_LEVEL_KEYS
    assert read_model["schema_version"] == READ_MODEL_SCHEMA_VERSION
    assert read_model["read_model_id"] == READ_MODEL_ID
    assert read_model["surface_name"] == "Inkling Model Atlas"
    assert read_model["product_name"] == "Horizon Geometry Lab"
    assert read_model["workspace_name"] == "Neural Atlas"
    assert read_model["evidence_class"] == READ_MODEL_EVIDENCE_CLASS
    assert read_model["claim_classification"] == (
        READ_MODEL_CLAIM_CLASSIFICATION
    )
    assert read_model["authority_state"] == "VIEW_ONLY"
    assert read_model["scientific_claim_ready"] is False
    assert read_model["raw_payloads_included"] is False
    assert read_model["research_recomputation_performed"] is False
    assert read_model["subject_ref"] == {
        "subject_id": observer.MODEL_ID,
        "subject_kind": "LOCAL_MODEL_CHECKPOINT",
        "label": "Inkling-2-Mini-oQ4e-mtp · oQ4e MLX · M1 Max",
    }
    assert read_model["contract_ref"] == {
        "contract_id": CONTRACT_ID,
        "path": str(CONTRACT_PATH),
        "canonical_sha256": canonical_json_sha256(setup.contract),
    }
    assert read_model["catalog_ref"] == {
        "catalog_id": CATALOG_ID,
        "schema_version": "sno.inkling2_model_catalog.v1",
        "canonical_sha256": CATALOG_CANONICAL_SHA256,
    }
    assert len(read_model["observer_frame"]["canonical_sha256"]) == 64
    assert read_model["observer_frame"]["canonical_sha256"] == (
        canonical_json_sha256(
            {
                key: value
                for key, value in read_model["observer_frame"].items()
                if key != "canonical_sha256"
            }
        )
    )

    connection = read_model["connection"]
    assert connection["connection_kind"] == (
        "METADATA_ONLY_CHECKPOINT_IDENTITY_WITH_AGGREGATE_CAPTURE_PACKAGE"
    )
    assert connection["live_session_opened"] is False
    assert connection["model_load_performed"] is False
    assert connection["model_weights_loaded"] is False
    assert connection["capture_interface_state"] == CAPTURE_INTERFACE_STATE
    assert connection["capture_authorization_flag"] == (
        CAPTURE_AUTHORIZATION_FLAG
    )
    assert connection["capture_protocol_id"] == (
        "neural_geometry_inkling2_model_atlas_capture_protocol_v2"
    )
    assert connection["capture_protocol_path"] == str(
        capture.PROTOCOL_PATH
    )
    assert connection["capture_execution_authorized"] is False
    assert connection["capture_package_id"] == (
        setup.capture_package["package_id"]
    )
    assert connection["capture_one_shot_run_id"] == capture.RESERVED_RUN_ID
    assert connection["capture_authorization_consumed"] is True
    assert connection[
        "capture_retry_under_same_protocol_authorized"
    ] is False

    layers = read_model["layers"]
    assert [layer["layer_index"] for layer in layers] == list(range(24))
    for layer in layers:
        assert layer["evidence_state"] == "MEASURED_AGGREGATE_PRESENT"
        assert layer["measured_visit_indices"] == layer["visit_indices"]
        assert layer["source_binding_id"] == (
            f"binding_layer_{layer['layer_index']:02d}"
        )
    assert layers[0]["measured_visit_indices"] == [0]
    assert layers[8]["measured_visit_indices"] == [8, 20, 32]
    assert layers[17]["measured_visit_indices"] == [17, 29, 41]
    assert layers[18]["measured_visit_indices"] == [42]

    visits = read_model["visits"]
    assert [visit["visit_index"] for visit in visits] == list(range(49))
    v2_set = set(V2_EXPERIMENT_CAPTURE_VISIT_INDICES)
    for visit in visits:
        index = visit["visit_index"]
        assert visit["evidence_state"] in (
            "MEASURED_AGGREGATE_PRESENT",
            "ABSTAINED_IDENTICAL_UNIT_STATES",
            "ABSTAINED_CONSTANT_DISTANCE_RANKS",
            "NOT_MEASURED",
        )
        assert visit["captured_in_full_model_capture_package"] is True
        assert visit["captured_in_v2_experiment_package"] is (
            index in v2_set
        )
        assert visit["captured_group_count"] == 26
        assert visit["source_binding_id"] == f"binding_visit_{index:02d}"
        assert "captured_in_aggregate_package" not in visit
    visit0 = visits[0]
    assert visit0["evidence_state"] == "ABSTAINED_IDENTICAL_UNIT_STATES"
    assert visit0["measured_group_count"] == 0
    assert visit0["abstained_group_count"] == 26
    assert visit0["vector_status_counts"] == {
        "ABSTAIN_IDENTICAL_UNIT_STATES": 26
    }
    for visit in visits[1:]:
        assert visit["evidence_state"] == "MEASURED_AGGREGATE_PRESENT"
        assert visit["measured_group_count"] == 26
        assert visit["abstained_group_count"] == 0
        assert visit["vector_status_counts"] == {"MEASURED_VECTOR": 26}
    for index in IDENTICAL_PRELUDE_VISIT_INDICES:
        assert visits[index]["identical_prelude_state"] is True
    assert visits[48]["block"] == "final_readout"
    assert visits[48]["layer_index"] is None
    assert visits[48]["captured_in_v2_experiment_package"] is True

    coverage = read_model["visit_coverage"]
    assert coverage["total_visit_state_count"] == 49
    assert coverage["captured_visit_indices"] == list(range(49))
    assert coverage["captured_count"] == 49
    assert coverage["measured_visit_indices"] == list(range(1, 49))
    assert coverage["measured_count"] == 48
    assert coverage["abstained_visit_indices"] == [0]
    assert coverage["abstained_count"] == 1
    assert coverage["not_measured_visit_indices"] == []
    assert coverage["not_measured_count"] == 0
    assert coverage["identical_prelude_visit_indices"] == [6, 18, 30]
    assert coverage["captured_visit_count_includes_final_readout"] is True
    assert coverage["v2_experiment_package_capture_visit_indices"] == (
        CAPTURE_VISITS
    )
    assert coverage["v2_experiment_package_capture_count"] == 11
    assert coverage["capture_package_id"] == (
        setup.capture_package["package_id"]
    )
    assert coverage["capture_one_shot_run_id"] == capture.RESERVED_RUN_ID
    assert coverage["overlap_vector_max_absolute_difference"] == 0.0

    vectors = read_model["captured_visit_vectors"]
    assert [item["visit_index"] for item in vectors] == list(range(49))
    assert all(item["group_count"] == 26 for item in vectors)
    assert all(
        item["metric_names"] == list(observer.FORMAL_V1_METRIC_NAMES)
        for item in vectors
    )
    for item in vectors:
        group_ids = [
            group["group_id"] for group in item["group_vectors"]
        ]
        assert group_ids == sorted(group_ids)
    assert vectors[0]["measured_group_count"] == 0
    assert vectors[0]["abstained_group_count"] == 26
    assert vectors[0]["vector_status_counts"] == {
        "ABSTAIN_IDENTICAL_UNIT_STATES": 26
    }
    for group in vectors[0]["group_vectors"]:
        assert group["status"] == "ABSTAIN_IDENTICAL_UNIT_STATES"
        assert group["vector"] is None
    for visit_index in range(1, 49):
        item = vectors[visit_index]
        assert item["measured_group_count"] == 26
        assert item["abstained_group_count"] == 0
        assert item["vector_status_counts"] == {"MEASURED_VECTOR": 26}
        for group in item["group_vectors"]:
            assert group["status"] == "MEASURED_VECTOR"
    capture_by_group = {
        str(row["group_id"]): row for row in setup.capture_rows
    }
    for visit_index in (0, 6, 18, 30, 48):
        item = vectors[visit_index]
        for group in item["group_vectors"]:
            assert group["vector"] == capture_by_group[group["group_id"]][
                "vectors"
            ][str(visit_index)]
            assert group["status"] == capture_by_group[
                group["group_id"]
            ]["vector_status"][str(visit_index)]
            assert group["prompt_set_id"] == capture_by_group[
                group["group_id"]
            ]["prompt_set_id"]
            assert group["role"] == capture_by_group[group["group_id"]][
                "role"
            ]
            assert group["is_negative_control"] is capture_by_group[
                group["group_id"]
            ]["is_negative_control"]

    assert read_model["loop_dynamics"] == build_loop_dynamics_diagnostic(
        catalog=setup.catalog, capture_package=setup.capture_package
    )


def test_read_model_carries_experiment_evidence(
    setup: SimpleNamespace,
) -> None:
    evidence = setup.read_model["experiment_evidence"]
    aggregate = evidence["aggregate_package"]
    payloads = setup.payloads

    assert aggregate["package_id"] == payloads["manifest"]["package_id"]
    assert aggregate["one_shot_run_id"] == payloads["manifest"]["one_shot_run_id"]
    assert aggregate["evidence_stage"] == "E2"
    assert aggregate["authorization_consumed"] is True
    assert aggregate["retry_under_same_protocol_authorized"] is False
    assert aggregate["replication_opened"] is False
    assert aggregate["capture_visit_indices"] == CAPTURE_VISITS
    assert aggregate["role_counts"] == {
        "shortcut_training": 14,
        "shortcut_calibration": 6,
        "primary_evaluation": 6,
    }

    g4 = evidence["g4_nominal"]
    stored_g4 = payloads["g4_result"]
    assert g4["gate_outcome"] == "PASS"
    assert g4["candidate_macro_error"] == 0.39248446609602466
    assert g4["candidate_macro_error"] == (
        stored_g4["candidate"]["evaluation"]["macro_error"]
    )
    assert g4["structured_subgroup_macro_error"] == 0.5240028102154874
    assert g4["structured_subgroup_macro_error"] == (
        stored_g4["structured_subgroup_macro_error"]
    )
    assert g4["control_subgroup_macro_error"] == 0.26096612197656177
    assert g4["tolerance"] == 0.5
    assert g4["confirmatory_pass"] is True
    assert g4["source_binding_id"] == "binding_g4_nominal"

    cells = evidence["g5_cells"]
    assert len(cells) == 9
    assert all(
        cell["classification"] == "candidate_fixed_map_neighbor"
        for cell in cells
    )
    assert all(cell["gate_outcome"] == "PASS" for cell in cells)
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
    assert evidence["classification_counts"] == {
        "candidate_fixed_map_neighbor": 9
    }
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

    capture_evidence = evidence["full_model_capture_package"]
    capture_plan = setup.capture_package["payloads"]["plan"]
    capture_summary = setup.capture_package["payloads"]["summary"]
    assert capture_evidence["package_id"] == (
        setup.capture_package["package_id"]
    )
    assert capture_evidence["one_shot_run_id"] == capture.RESERVED_RUN_ID
    assert capture_evidence["protocol_id"] == capture.PROTOCOL_ID
    assert capture_evidence["protocol_canonical_sha256"] == (
        capture.PROTOCOL_CANONICAL_SHA256
    )
    assert capture_evidence["protocol_file_sha256"] == (
        capture.PROTOCOL_FILE_SHA256
    )
    assert capture_evidence["evidence_stage"] == "E1"
    assert capture_evidence["evidence_maturity"] == "EXPLORATORY_MODEL"
    assert capture_evidence["authorization_consumed"] is True
    assert capture_evidence[
        "retry_under_same_protocol_authorized"
    ] is False
    assert capture_evidence["replication_opened"] is False
    assert capture_evidence["group_count"] == 26
    assert capture_evidence["visit_state_count"] == 49
    assert capture_evidence["observed_visit_indices"] == list(range(49))
    assert capture_evidence["measured_vector_count"] == 1248
    assert capture_evidence["abstained_vector_count"] == 26
    assert capture_evidence["vector_status_counts"] == {
        "MEASURED_VECTOR": 1248,
        "ABSTAIN_IDENTICAL_UNIT_STATES": 26,
    }
    assert capture_evidence["visit_level_measured_count"] == 48
    assert capture_evidence["visit_level_abstained_count"] == 1
    assert capture_evidence["prompt_count"] == (
        capture_plan["timings"]["prompt_count"]
    )
    assert capture_evidence["active_token_count"] == (
        capture_plan["timings"]["active_token_count"]
    )
    assert capture_evidence["host"] == capture_plan["host"]
    assert capture_evidence["python"] == capture_plan["python"]
    assert capture_evidence["platform"] == capture_plan["platform"]
    assert capture_evidence["claim_classification"] == (
        capture_summary["claim_classification"]
    )
    assert capture_evidence["source_package_path_outside_git"] == str(
        setup.capture_package_dir.resolve()
    )
    assert capture_evidence["loop_dynamics_source_binding_id"] == (
        "binding_loop_dynamics"
    )
    assert capture_evidence["source_binding_id"] == "binding_capture_package"


def test_read_model_binds_every_source_binding(
    setup: SimpleNamespace,
) -> None:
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

    assert len(bindings) == 87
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
    referenced.add(evidence["full_model_capture_package"]["source_binding_id"])
    referenced.add(
        evidence["full_model_capture_package"]["loop_dynamics_source_binding_id"]
    )
    referenced.add(read_model["loop_dynamics"]["source_binding_id"])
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

    for layer in read_model["layers"]:
        binding = binding_by_id[layer["source_binding_id"]]
        assert binding["artifact_id"] == CATALOG_ID
        assert binding["json_pointer"] == f"/layers/{layer['layer_index']}"
    capture_plan_digest = setup.capture_package["files"]["plan"][
        "canonical_sha256"
    ]
    capture_manifest_digest = setup.capture_package["files"]["manifest"][
        "canonical_sha256"
    ]
    capture_visit_vectors_digest = setup.capture_package["files"][
        "visit_vectors"
    ]["canonical_sha256"]
    for visit in read_model["visits"]:
        binding = binding_by_id[visit["source_binding_id"]]
        assert binding["artifact_id"] == "inkling2_capture_plan"
        assert binding["canonical_sha256"] == capture_plan_digest
        assert binding["json_pointer"] == "/capture_visits"
        assert binding["evidence_class"] == "INKLING2_FULL_MODEL_AGGREGATE_CAPTURE"
        assert binding["claim_classification"] == (
            "full_model_capture_metadata_only_no_scientific_claim"
        )
    assert binding_by_id["binding_g4_nominal"]["artifact_id"] == (
        "inkling2_g4_result"
    )
    assert binding_by_id["binding_g4_nominal"]["json_pointer"] == (
        "/confirmatory_pass"
    )
    for index in range(9):
        binding = binding_by_id[f"binding_g5_cell_{index:02d}"]
        assert binding["artifact_id"] == "inkling2_g5_result"
        assert binding["json_pointer"] == f"/cell_results/{index}"
    assert binding_by_id["binding_aggregate_package"]["artifact_id"] == (
        "inkling2_manifest"
    )
    assert binding_by_id["binding_capture_package"]["artifact_id"] == (
        "inkling2_capture_manifest"
    )
    assert binding_by_id["binding_capture_package"]["canonical_sha256"] == (
        capture_manifest_digest
    )
    assert binding_by_id["binding_capture_package"]["json_pointer"] == (
        "/package_id"
    )
    assert binding_by_id["binding_capture_package"]["evidence_class"] == (
        "INKLING2_FULL_MODEL_AGGREGATE_CAPTURE"
    )
    assert binding_by_id["binding_loop_dynamics"]["artifact_id"] == (
        "inkling2_capture_visit_vectors"
    )
    assert binding_by_id["binding_loop_dynamics"]["canonical_sha256"] == (
        capture_visit_vectors_digest
    )
    assert binding_by_id["binding_loop_dynamics"]["json_pointer"] == (
        "/0/vectors"
    )
    assert binding_by_id["binding_loop_dynamics"]["evidence_class"] == (
        "INKLING2_LOOP_DYNAMICS_DIAGNOSTIC"
    )
    assert binding_by_id["binding_loop_dynamics"]["rendered_fields"] == [
        "layer_index",
        "visit_by_pass",
        "pass_transitions",
        "status",
        "usable_group_count",
        "excluded_group_count",
        "mean_vector_rmse",
        "max_vector_rmse",
        "zero_delta",
        "identical_prelude_check",
    ]
    assert binding_by_id["binding_model_atlas_contract"]["artifact_id"] == (
        CONTRACT_ID
    )
    assert binding_by_id["binding_model_atlas_contract"]["json_pointer"] == (
        "/capture_authorization_flag"
    )

    assert len(read_model["lineage_nodes"]) == 6
    assert len(read_model["lineage_edges"]) == 6
    lineage_nodes_by_id = {
        node["artifact_id"]: node for node in read_model["lineage_nodes"]
    }
    capture_protocol_node = lineage_nodes_by_id[
        "neural_geometry_inkling2_model_atlas_capture_protocol_v2"
    ]
    assert capture_protocol_node["artifact_kind"] == "EXECUTION_PROTOCOL"
    assert capture_protocol_node["schema_version"] == (
        "sno.neural_geometry_inkling2_model_atlas_capture_protocol.v2"
    )
    assert capture_protocol_node["canonical_sha256"] == (
        capture.PROTOCOL_CANONICAL_SHA256
    )
    assert capture_protocol_node["evidence_maturity"] == "CONTRACT"
    assert capture_protocol_node["gate_outcome"] == "NOT_RUN"
    assert capture_protocol_node["authority_state"] == "VIEW_ONLY"
    assert capture_protocol_node["evidence_class"] == (
        "PAYLOAD_FREE_PREEXECUTION_FULL_MODEL_OBSERVER_CAPTURE_PROTOCOL"
    )
    assert capture_protocol_node["claim_classification"] == (
        "preexecution_capture_protocol_not_model_measurement_or_scientific_evidence"
    )
    capture_package_node = lineage_nodes_by_id[
        setup.capture_package["package_id"]
    ]
    assert capture_package_node["artifact_kind"] == "FULL_MODEL_CAPTURE_PACKAGE"
    assert capture_package_node["schema_version"] == (
        "sno.inkling2_model_atlas_capture_manifest.v2"
    )
    assert capture_package_node["canonical_sha256"] == capture_manifest_digest
    assert capture_package_node["evidence_maturity"] == "EXPLORATORY_MODEL"
    assert capture_package_node["gate_outcome"] == "PASS"
    assert capture_package_node["authority_state"] == "VIEW_ONLY"
    assert capture_package_node["evidence_class"] == (
        "INKLING2_FULL_MODEL_AGGREGATE_CAPTURE"
    )
    assert capture_package_node["claim_classification"] == (
        "full_model_capture_metadata_only_no_scientific_claim"
    )
    edges = {
        (
            edge["from_artifact_id"],
            edge["to_artifact_id"],
            edge["relation"],
        )
        for edge in read_model["lineage_edges"]
    }
    assert (
        "neural_geometry_inkling2_model_atlas_capture_protocol_v2",
        setup.capture_package["package_id"],
        "GENERATES",
    ) in edges
    assert (
        "neural_geometry_inkling2_mini_experiment_set_v1",
        "neural_geometry_inkling2_model_atlas_capture_protocol_v2",
        "BINDS",
    ) in edges

    assert len(read_model["source_artifacts"]) == 10
    assert [entry["role"] for entry in read_model["source_artifacts"]] == [
        "plan",
        "group_metric_vectors",
        "g4_result",
        "g5_result",
        "summary",
        "manifest",
        "capture_plan",
        "capture_visit_vectors",
        "capture_summary",
        "capture_manifest",
    ]
    artifact_ids = [
        artifact["artifact_id"] for artifact in read_model["source_artifacts"]
    ]
    assert artifact_ids[:6] == [
        f"inkling2_{role}"
        for role in (
            "plan",
            "group_metric_vectors",
            "g4_result",
            "g5_result",
            "summary",
            "manifest",
        )
    ]
    assert artifact_ids[6:] == [
        "inkling2_capture_plan",
        "inkling2_capture_visit_vectors",
        "inkling2_capture_summary",
        "inkling2_capture_manifest",
    ]
    for artifact in read_model["source_artifacts"]:
        assert artifact["path"]
        assert len(artifact["sha256"]) == 64
        assert len(artifact["canonical_sha256"]) == 64

    assert read_model["blockers"] == [
        "NO_RETRY_UNDER_CONSUMED_V1_OR_V2_PROTOCOL",
        "FULL_MODEL_CAPTURE_ONE_SHOT_CONSUMED",
        "FOUR_LETTERS_REPLICATION_GROUPS_SEALED",
        "STRUCTURED_SUBGROUP_ABOVE_TOLERANCE",
        "ATLAS_ADMISSION_NOT_ESTABLISHED",
        "FRESH_PROMPT_GENERALIZATION_NOT_ESTABLISHED",
        "PRODUCT_READINESS_NOT_ESTABLISHED",
    ]
    assert [entry["ledger_id"] for entry in read_model["failure_ledger"]] == [
        "ledger_structured_subgroup_above_tolerance",
        "ledger_v1_v2_consumed_no_retry",
        "ledger_replication_groups_sealed",
        "ledger_full_model_capture_one_shot_consumed",
        "ledger_atlas_admission_not_established",
    ]
    capture_ledger = read_model["failure_ledger"][3]
    assert capture_ledger["kind"] == "AUTHORITY_BLOCK"
    assert capture_ledger["severity"] == "CRITICAL"
    assert capture_ledger["gate_outcome"] == "BLOCKED"
    assert capture_ledger["source_binding_id"] == "binding_capture_package"
    assert capture_ledger["blocking"] is True
    assert capture_ledger["detail"] == (
        "The full-model capture one-shot is consumed; no retry, refit, or "
        "regeneration under the same protocol is authorized."
    )
    subgroup_ledger = read_model["failure_ledger"][0]
    assert subgroup_ledger["kind"] == "GATE_FAILURE"
    assert subgroup_ledger["gate_outcome"] == "FAIL"
    assert "0.5240028102154874" in subgroup_ledger["detail"]
    assert "0.5" in subgroup_ledger["detail"]

    assert len(read_model["limitations"]) == 9
    state_summary = read_model["state_summary"]
    assert state_summary["layer_count"] == 24
    assert state_summary["visit_state_count"] == 49
    assert state_summary["captured_visit_count"] == 49
    assert state_summary["measured_visit_count"] == 48
    assert state_summary["abstained_visit_count"] == 1
    assert state_summary["not_measured_visit_count"] == 0
    assert state_summary["measured_vector_count"] == 1248
    assert state_summary["abstained_vector_count"] == 26
    assert state_summary["v2_experiment_capture_visit_count"] == 11
    assert state_summary["module_family_count"] == 14
    assert state_summary["global_component_count"] == 5
    assert state_summary["g4_gate_outcome"] == "PASS"
    assert state_summary["g5_cell_count"] == 9
    assert state_summary["g5_candidate_cell_count"] == 9
    assert state_summary["g5_classification_counts"] == {
        "candidate_fixed_map_neighbor": 9
    }
    assert state_summary["loop_core_layer_count"] == 12
    assert state_summary["identical_prelude_identical"] is True
    assert state_summary["capture_authorization_consumed"] is True
    assert state_summary["blocker_count"] == 7
    assert state_summary["failure_ledger_count"] == 5
    assert state_summary["source_binding_count"] == 87
    assert state_summary["live_session_opened"] is False
    assert state_summary["model_load_performed"] is False
    assert state_summary["scientific_claim_ready"] is False
    assert state_summary["atlas_admission_established"] is False


def test_read_model_rejects_prohibited_keys_and_mutations(
    setup: SimpleNamespace,
) -> None:
    base = setup.read_model

    def validate(mutated: dict[str, object]) -> dict[str, object]:
        return validate_inkling2_model_atlas_v2_read_model(
            mutated,
            contract=setup.contract,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            capture_package=setup.capture_package,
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

    prohibited_loop = deepcopy(base)
    prohibited_loop["loop_dynamics"]["logits"] = []
    result = validate(prohibited_loop)
    assert result["valid"] is False
    assert result["errors"]
    assert any(
        error.startswith("prohibited_raw_key:$.loop_dynamics.logits")
        for error in result["errors"]
    )

    mutated_visit = deepcopy(base)
    mutated_visit["visits"][8]["evidence_state"] = "NOT_MEASURED"
    result = validate(mutated_visit)
    assert result["valid"] is False
    assert "visit_not_measured:8" in result["errors"]
    assert "read_model_section_mismatch:visits" in result["errors"]
    assert "read_model_not_exact_regeneration" in result["errors"]

    mutated_layer = deepcopy(base)
    mutated_layer["layers"][0]["measured_visit_indices"] = []
    result = validate(mutated_layer)
    assert result["valid"] is False
    assert "layer_measured_visits_incomplete:0" in result["errors"]
    assert "read_model_section_mismatch:layers" in result["errors"]
    assert "read_model_not_exact_regeneration" in result["errors"]

    mutated_loop = deepcopy(base)
    mutated_loop["loop_dynamics"]["layer_transitions"][0]["pass_transitions"][0][
        "mean_vector_rmse"
    ] = 1.0
    result = validate(mutated_loop)
    assert result["valid"] is False
    assert "read_model_section_mismatch:loop_dynamics" in result["errors"]
    assert "read_model_not_exact_regeneration" in result["errors"]

    mutated_loop_flag = deepcopy(base)
    mutated_loop_flag["loop_dynamics"]["claim_upgrade"] = True
    result = validate(mutated_loop_flag)
    assert result["valid"] is False
    assert "invalid_loop_dynamics_field:claim_upgrade" in result["errors"]

    mutated_contract_ref = deepcopy(base)
    mutated_contract_ref["contract_ref"]["canonical_sha256"] = "0" * 64
    result = validate(mutated_contract_ref)
    assert result["valid"] is False
    assert "contract_ref_digest_mismatch" in result["errors"]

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

    mutated_coverage = deepcopy(base)
    mutated_coverage["visit_coverage"]["captured_count"] = 11
    mutated_coverage["visit_coverage"]["not_measured_count"] = 38
    result = validate(mutated_coverage)
    assert result["valid"] is False
    assert "captured_visit_count_mismatch" in result["errors"]
    assert "not_measured_visit_count_mismatch" in result["errors"]
    assert "read_model_section_mismatch:visit_coverage" in result["errors"]

    mutated_overlap = deepcopy(base)
    mutated_overlap["visit_coverage"]["overlap_vector_max_absolute_difference"] = 0.5
    result = validate(mutated_overlap)
    assert result["valid"] is False
    assert "read_model_section_mismatch:visit_coverage" in result["errors"]

    mutated_vectors = deepcopy(base)
    mutated_vectors["captured_visit_vectors"][1]["group_vectors"][0]["vector"][
        0
    ] = 123.0
    result = validate(mutated_vectors)
    assert result["valid"] is False
    assert "read_model_section_mismatch:captured_visit_vectors" in result["errors"]

    mutated_abstained_vector = deepcopy(base)
    mutated_abstained_vector["captured_visit_vectors"][0]["group_vectors"][0][
        "vector"
    ] = [0.0, 0.0, 0.0, 0.0]
    result = validate(mutated_abstained_vector)
    assert result["valid"] is False
    assert (
        "captured_visit_vectors_abstained_vector_present:0" in result["errors"]
    )


def test_builder_fails_closed_on_invalid_inputs(
    setup: SimpleNamespace,
) -> None:
    with pytest.raises(ValueError, match="created_at"):
        build_inkling2_model_atlas_v2_read_model(
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            capture_package=setup.capture_package,
            contract=setup.contract,
            created_at="",
        )
    with pytest.raises(ValueError, match="contract"):
        build_inkling2_model_atlas_v2_read_model(
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            capture_package=setup.capture_package,
            contract={"contract_id": "tampered"},
            created_at="2026-12-27T00:00:00Z",
        )
    with pytest.raises(ValueError, match="aggregate"):
        build_inkling2_model_atlas_v2_read_model(
            catalog=setup.catalog,
            aggregate_package={"valid": False},
            capture_package=setup.capture_package,
            contract=setup.contract,
            created_at="2026-12-27T00:00:00Z",
        )
    with pytest.raises(ValueError, match="capture"):
        build_inkling2_model_atlas_v2_read_model(
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            capture_package={"valid": False},
            contract=setup.contract,
            created_at="2026-12-27T00:00:00Z",
        )


# ---------------------------------------------------------------------------
# HTML renderer and validator
# ---------------------------------------------------------------------------


def test_html_contains_required_text_and_tables(
    setup: SimpleNamespace,
) -> None:
    read_model = setup.read_model
    content = render_inkling2_model_atlas_v2_html(read_model)
    validation = validate_inkling2_model_atlas_v2_html(
        content,
        read_model=read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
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

    assert content == render_inkling2_model_atlas_v2_html(read_model)
    assert content.count('class="visit-cell') == 49
    assert content.count('class="visit-cell inspectable visit-measured"') == 48
    assert content.count('class="visit-cell inspectable visit-abstained"') == 1
    assert content.count('class="visit-cell inspectable visit-unmeasured"') == 0
    assert content.count('<tr class="visit-row"') == 49
    assert content.count('<tr class="layer-row') == 24
    assert content.count('<tr class="loop-transition-row"') == 12
    assert content.count('<tr class="loop-metric-mean-row"') == 36
    assert content.count('<tr class="loop-metric-max-row"') == 36
    assert content.count('<tr class="loop-group-rmse-row"') == 36
    assert content.count('<tr class="vector-row">') == 49 * 26
    assert content.count('class="vector-table"') == 49
    assert content.count('<tr class="g5-cell-row"') == 9
    assert content.count('<tr class="ledger-row"') == 5
    assert content.count("Table equivalent") >= 6
    assert content.count("v2 experiment + full capture") == 11
    assert "Neural Atlas · Inkling-2-Mini Model Atlas v2" in content
    assert "Full-model capture" in content
    assert "Loop dynamics" in content
    assert "Not a convergence theorem" in content
    assert "diagnostic only; no claim upgrade" in content
    assert "Explicit abstention" in content
    assert "Not measured" in content
    assert "ABSTAIN_IDENTICAL_UNIT_STATES" in content
    assert "ABSTAINED_IDENTICAL_UNIT_STATES" in content
    assert (
        "49 / 49 VISIT STATES CAPTURED · 48 MEASURED · 1 ABSTAINED · "
        "0 NOT MEASURED"
    ) in content
    assert (
        "49 of 49 visit states are captured from the aggregate-only full-model "
        "capture package; 48 measured, 1 explicitly abstained, 0 not measured; "
        "no value is imputed."
        in content
    )
    assert (
        "One-shot full-model capture is consumed; retry under the same protocol "
        "is forbidden. No live model session is opened by this view."
        in content
    )
    assert "MEASURED_AGGREGATE_PRESENT" in content
    assert "49 visits × 26 groups" in content
    visit0_row_start = content.index('<tr class="visit-row" data-visit-index="0">')
    visit0_row_end = content.index("</tr>", visit0_row_start)
    visit0_row = content[visit0_row_start:visit0_row_end]
    assert "ABSTAIN_IDENTICAL_UNIT_STATES" in visit0_row
    assert "Not measured" in visit0_row
    assert "observer-ablation__visit24-penultimate-to48-final" in content
    assert "atlas-ineligible by design" in content
    assert 'data-binding-id="binding_visit_00"' in content
    assert 'data-binding-id="binding_visit_08"' in content
    assert 'data-binding-id="binding_layer_00"' in content
    assert 'id="i-binding"' in content
    assert 'id="i-pointer"' in content
    assert "Content-Security-Policy" in content
    assert "prefers-reduced-motion" in content
    assert "@media print" in content
    assert "inspect('binding_visit_00');" in content
    assert 'id="full-model-capture"' in content
    assert 'id="loop-dynamics"' in content
    assert 'id="identical-prelude-table"' in content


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
    content = render_inkling2_model_atlas_v2_html(read_model)

    mutated_text = content.replace(
        "No research recomputation", "Research recomputation enabled"
    )
    validation = validate_inkling2_model_atlas_v2_html(
        mutated_text,
        read_model=read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
    )
    assert validation["valid"] is False
    assert "html_not_exact_regeneration" in validation["errors"]
    assert (
        "required_html_text_missing:No research recomputation"
        in validation["errors"]
    )

    mutated_required = content.replace(
        "Not a convergence theorem", "Gradient descent result"
    )
    validation = validate_inkling2_model_atlas_v2_html(
        mutated_required,
        read_model=read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
    )
    assert validation["valid"] is False
    assert (
        "required_html_text_missing:Not a convergence theorem"
        in validation["errors"]
    )

    mutated_prohibited = content.replace(
        "View only", "View only https://example.invalid"
    )
    validation = validate_inkling2_model_atlas_v2_html(
        mutated_prohibited,
        read_model=read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
    )
    assert validation["valid"] is False
    assert "prohibited_html_substring:https://" in validation["errors"]

    mutated_key = content.replace("View only", 'View only "hidden_states"')
    validation = validate_inkling2_model_atlas_v2_html(
        mutated_key,
        read_model=read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
    )
    assert validation["valid"] is False
    assert "prohibited_raw_key_rendered:hidden_states" in validation["errors"]

    mutated_model = deepcopy(read_model)
    mutated_model["authority_state"] = "EXECUTE"
    validation = validate_inkling2_model_atlas_v2_html(
        content,
        read_model=mutated_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
    )
    assert validation["valid"] is False
    assert "read_model_invalid" in validation["errors"]


# ---------------------------------------------------------------------------
# Package writer / loader / CLI
# ---------------------------------------------------------------------------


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
    assert manifest_first["package_id"] == (
        "neural_atlas_inkling2_model_atlas_v2_package"
    )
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

    loaded = load_inkling2_model_atlas_v2_package(
        repo_root=REPO_ROOT,
        package_dir=first,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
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
    assert validation_receipt["read_model_validation"][
        "loop_core_layer_count"
    ] == 12
    assert validation_receipt["read_model_validation"][
        "identical_prelude_identical"
    ] is True
    assert validation_receipt["html_validation"]["valid"] is True


def test_package_writer_refuses_repo_and_nonempty(
    setup: SimpleNamespace, tmp_path: Path
) -> None:
    repo_internal = REPO_ROOT / "generated-inkling2-model-atlas-v2-test"
    with pytest.raises(RuntimeError, match="inside repo"):
        write_inkling2_model_atlas_v2_package(
            repo_root=REPO_ROOT,
            output_dir=repo_internal,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            capture_package=setup.capture_package,
            contract=setup.contract,
            created_at="2026-12-27T00:00:00Z",
        )
    assert not repo_internal.exists()

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "existing.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="absent or empty"):
        write_inkling2_model_atlas_v2_package(
            repo_root=REPO_ROOT,
            output_dir=nonempty,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            capture_package=setup.capture_package,
            contract=setup.contract,
            created_at="2026-12-27T00:00:00Z",
        )


def test_loader_rejects_extra_file_symlink_digest_tamper_and_stale_receipt(
    setup: SimpleNamespace, tmp_path: Path
) -> None:
    def load(package_dir: Path) -> dict[str, object]:
        return load_inkling2_model_atlas_v2_package(
            repo_root=REPO_ROOT,
            package_dir=package_dir,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            capture_package=setup.capture_package,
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

    html_tamper_dir = tmp_path / "html-tamper"
    _write_valid_package(setup, html_tamper_dir)
    html_path = html_tamper_dir / "index.html"
    html_path.write_text(
        html_path.read_text(encoding="utf-8").replace(
            "View only", "View only https://example.invalid"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="digest mismatch"):
        load(html_tamper_dir)


def test_cli_main_and_validate_main(
    setup: SimpleNamespace,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    temp_repo = setup.temp_repo
    output_dir = tmp_path / "cli_output"

    exit_code = atlas.main(
        [
            "--repo-root",
            str(temp_repo),
            "--inkling2-package-dir",
            str(setup.aggregate_dir),
            "--capture-package-dir",
            str(setup.capture_package_dir),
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
            str(setup.aggregate_dir),
            "--capture-package-dir",
            str(setup.capture_package_dir),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert report["valid"] is True
    assert report["read_model_id"] == READ_MODEL_ID
    assert report["layer_count"] == 24
    assert report["visit_state_count"] == 49
    assert report["captured_visit_count"] == 49
    assert report["not_measured_visit_count"] == 0
    assert report["g5_cell_count"] == 9
    assert report["loop_core_layer_count"] == 12
    assert report["identical_prelude_identical"] is True
    assert report["authority_state"] == "VIEW_ONLY"
    assert report["scientific_claim_ready"] is False


def test_cli_constants_match_frozen_catalog() -> None:
    catalog = build_inkling2_model_catalog()
    validation = validate_inkling2_model_catalog(catalog)
    assert validation["valid"] is True
    assert validation["canonical_sha256"] == CATALOG_CANONICAL_SHA256
    assert CONTRACT_ID == "neural_atlas_inkling2_model_atlas_v2"
    assert CONTRACT_SCHEMA_VERSION == (
        "sno.neural_atlas_inkling2_model_atlas_contract.v2"
    )
