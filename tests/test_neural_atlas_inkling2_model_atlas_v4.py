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
from typing import Any

import numpy as np
import pytest

import neural_geometry.neural_atlas_inkling2_model_atlas as v1
import neural_geometry.neural_atlas_inkling2_model_atlas_v2 as v2
import neural_geometry.neural_atlas_inkling2_model_atlas_v3 as v3
import neural_geometry.neural_atlas_inkling2_model_atlas_v4 as atlas
from neural_geometry import inkling2_model_atlas_capture_v2 as capture
from neural_geometry import inkling2_module_tap_capture as module_tap
from neural_geometry import inkling2_module_tap_capture_v2 as module_tap_v2
from neural_geometry import inkling2_module_tap_diagnostics_v2 as diagnostics_v2
from neural_geometry import inkling2_observer as observer
from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.inkling2_model_catalog import (
    CATALOG_CANONICAL_SHA256,
    build_inkling2_model_catalog,
    validate_inkling2_model_catalog,
)
from neural_geometry.neural_atlas_inkling2_model_atlas_v4 import (
    CAPTURE_AUTHORIZATION_FLAG,
    CAPTURE_INTERFACE_STATE,
    CAPTURE_VISIT_INDICES,
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_ID,
    CONTRACT_PATH,
    CONTRACT_SCHEMA_VERSION,
    EXPECTED_LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING,
    EXPECTED_LONG_CONTEXT_TAP_PACKAGE_FILE_BINDINGS,
    HTML_VALIDATION_SCHEMA_VERSION,
    IDENTICAL_PRELUDE_VISIT_INDICES,
    LOOP_CORE_LAYERS,
    MANIFEST_SCHEMA_VERSION,
    MODULE_TAP_ONE_SHOT_RUN_ID,
    MODULE_TAP_PACKAGE_ID,
    PACKAGE_FILE_SET,
    PACKAGE_ID,
    PROHIBITED_HTML_SUBSTRINGS,
    READ_MODEL_CLAIM_CLASSIFICATION,
    READ_MODEL_EVIDENCE_CLASS,
    READ_MODEL_FILE_NAME,
    READ_MODEL_ID,
    READ_MODEL_SCHEMA_VERSION,
    REQUIRED_HTML_TEXT,
    VALIDATION_SCHEMA_VERSION,
    V2_EXPERIMENT_CAPTURE_VISIT_INDICES,
    build_inkling2_model_atlas_v4_read_model,
    load_inkling2_model_atlas_v4_package,
    render_inkling2_model_atlas_v4_html,
    validate_inkling2_model_atlas_v4_contract,
    validate_inkling2_model_atlas_v4_html,
    validate_inkling2_model_atlas_v4_read_model,
    write_inkling2_model_atlas_v4_package,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_V1_CONTRACT = load_json_object(REPO_ROOT / v1.CONTRACT_PATH)
REAL_V4_CONTRACT = load_json_object(REPO_ROOT / CONTRACT_PATH)
CAPTURE_PROTOCOL_FILE = REPO_ROOT / capture.PROTOCOL_PATH
ROSTER_PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_mini_execution_protocol_v2.json"
)
MODULE_TAP_PROTOCOL_FILE = REPO_ROOT / module_tap.PROTOCOL_PATH
REAL_ROSTER_PROTOCOL = load_json_object(REPO_ROOT / ROSTER_PROTOCOL_PATH)
CAPTURE_VISITS = [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]
TAP_IDS = ("visit_entry", "post_attention", "post_mlp")
STATE_TAP_IDS = ("visit_entry", "post_attention", "post_mlp")
ROUTING_TAP_ID = "moe_routing"
PROMPT_SET_IDS = (
    "long_context_compass_cycle_v0",
    "long_context_compass_cycle_shuffled_labels_v0",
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
    "module_tap_package",
    "module_tap_diagnostics",
    "long_context_module_tap_routing",
}

REAL_AGGREGATE_PACKAGE_DIR = Path(
    "$NG_LAB_ROOT/reports/"
    "2026-12-26-inkling2-mini-g4-g5-v2/package"
)
REAL_CAPTURE_PACKAGE_DIR = Path(
    "$NG_LAB_ROOT/reports/"
    "2026-12-27-inkling2-model-atlas-capture-v2/package"
)
REAL_MODULE_TAP_PACKAGE_DIR = Path(
    "$NG_LAB_ROOT/reports/"
    "2026-12-27-inkling2-module-tap-capture/package"
)
REAL_LONG_CONTEXT_TAP_PACKAGE_DIR = Path(
    "$NG_LAB_ROOT/reports/"
    "2026-12-27-inkling2-module-tap-capture-v2/package"
)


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
# Synthetic full-model capture v2 package (fake runtime, no MLX).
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


def _make_capture_args(tmp_path: Path) -> argparse.Namespace:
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
    args = _make_capture_args(base)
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
# Synthetic v2 aggregate-only experiment package.
# ---------------------------------------------------------------------------


def _synthetic_v2_payloads(capture_rows: list[dict]) -> dict[str, object]:
    binding = REAL_V4_CONTRACT["aggregate_package_binding"]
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
        "\n".join(
            json.dumps(row, sort_keys=True) for row in payloads["group_rows"]
        )
        + "\n",
        encoding="utf-8",
    )
    _write_json(package_dir / roles["g4_result"], payloads["g4_result"])
    _write_json(package_dir / roles["g5_result"], payloads["g5_result"])
    _write_json(package_dir / roles["summary"], payloads["summary"])
    binding = REAL_V4_CONTRACT["aggregate_package_binding"]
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


# ---------------------------------------------------------------------------
# Synthetic module-tap v1 package (26 groups x 145 tap-visits).
# ---------------------------------------------------------------------------


def _loop_pass(visit_index: int) -> int:
    if 6 <= visit_index <= 41:
        return (visit_index - 6) // 12
    return 0


def _schedule_key(visit_index: int) -> int:
    if visit_index in (6, 18, 30):
        return 6
    return visit_index


def _entry_vector(group_index: int, visit_index: int) -> list[float]:
    key = _schedule_key(visit_index)
    group = float(group_index + 1)
    return [
        0.01 * key + 0.05 * group,
        -0.02 * key + 0.10 * group,
        0.15 + 0.002 * group * (key + 1),
        -0.20 - 0.001 * key + 0.003 * group,
    ]


def _post_attention_vector(group_index: int, visit_index: int) -> list[float]:
    entry = _entry_vector(group_index, visit_index)
    key = _schedule_key(visit_index)
    pass_term = 0.01 * _loop_pass(visit_index)
    return [
        entry[0] + 0.25 + 0.001 * key + pass_term,
        entry[1] - 0.125,
        entry[2] + 0.0625,
        entry[3] - 0.03125,
    ]


def _post_mlp_vector(group_index: int, visit_index: int) -> list[float]:
    return _entry_vector(group_index, visit_index + 1)


def _build_module_tap_row(
    roster_entry: dict[str, Any], group_index: int
) -> dict[str, Any]:
    taps: dict[str, Any] = {}
    for tap_id in TAP_IDS:
        vectors: dict[str, list[float] | None] = {}
        statuses: dict[str, str] = {}
        scale_fit: dict[str, float | None] = {}
        for visit_index in range(49):
            key = str(visit_index)
            if tap_id != "visit_entry" and visit_index == 48:
                statuses[key] = "NOT_APPLICABLE_FINAL_READOUT"
                vectors[key] = None
                scale_fit[key] = None
                continue
            if tap_id == "visit_entry":
                if visit_index == 0 and group_index >= 2:
                    statuses[key] = "ABSTAIN_IDENTICAL_UNIT_STATES"
                    vectors[key] = None
                    scale_fit[key] = None
                    continue
                vectors[key] = _entry_vector(group_index, visit_index)
            elif tap_id == "post_attention":
                vectors[key] = _post_attention_vector(group_index, visit_index)
            else:
                vectors[key] = _post_mlp_vector(group_index, visit_index)
            statuses[key] = "MEASURED_VECTOR"
            scale_fit[key] = 1.0 + 0.001 * visit_index
        measured_count = sum(
            1 for status in statuses.values() if status == "MEASURED_VECTOR"
        )
        abstained_count = sum(
            1 for status in statuses.values() if status.startswith("ABSTAIN")
        )
        not_applicable_count = sum(
            1
            for status in statuses.values()
            if status == "NOT_APPLICABLE_FINAL_READOUT"
        )
        taps[tap_id] = {
            "observed_visit_indices": list(range(49)),
            "vectors": vectors,
            "vector_status": statuses,
            "scale_fit": scale_fit,
            "measured_count": measured_count,
            "abstained_count": abstained_count,
            "not_applicable_count": not_applicable_count,
        }
    unit_count = int(roster_entry["unit_count"])
    return {
        "schema_version": "sno.inkling2_module_tap_capture_vectors.v1",
        "group_id": str(roster_entry["group_id"]),
        "prompt_set_id": str(roster_entry["prompt_set_id"]),
        "role": str(roster_entry["role"]),
        "is_negative_control": bool(roster_entry["is_negative_control"]),
        "family_component_id": str(roster_entry["family_component_id"]),
        "prompt_count": int(roster_entry["prompt_count"]),
        "unit_count": unit_count,
        "active_token_count": int(roster_entry["prompt_count"]) * 3,
        "pair_count": unit_count * (unit_count - 1) // 2,
        "prompt_set_sha256": str(roster_entry["prompt_set_sha256"]),
        "prompt_sequence_sha256": str(roster_entry["prompt_sequence_sha256"]),
        "taps": taps,
        "measured_vector_count": sum(
            tap["measured_count"] for tap in taps.values()
        ),
        "abstained_vector_count": sum(
            tap["abstained_count"] for tap in taps.values()
        ),
        "not_applicable_count": sum(
            tap["not_applicable_count"] for tap in taps.values()
        ),
    }


def _write_synthetic_module_tap_package(
    package_dir: Path,
) -> dict[str, Any]:
    package_dir.mkdir(parents=True, exist_ok=True)
    roster = REAL_ROSTER_PROTOCOL["prompt_roster"]
    rows = [
        _build_module_tap_row(entry, index)
        for index, entry in enumerate(roster)
    ]
    protocol = json.loads(
        MODULE_TAP_PROTOCOL_FILE.read_text(encoding="utf-8")
    )
    counts = {
        "measured_vector_count": sum(
            row["measured_vector_count"] for row in rows
        ),
        "abstained_vector_count": sum(
            row["abstained_vector_count"] for row in rows
        ),
        "not_applicable_count": sum(
            row["not_applicable_count"] for row in rows
        ),
    }
    vector_status_counts: dict[str, int] = {}
    for row in rows:
        for tap in row["taps"].values():
            for status in tap["vector_status"].values():
                vector_status_counts[status] = (
                    vector_status_counts.get(status, 0) + 1
                )
    assert counts == {
        "measured_vector_count": 3746,
        "abstained_vector_count": 24,
        "not_applicable_count": 52,
    }
    package_id = MODULE_TAP_PACKAGE_ID
    run_id = MODULE_TAP_ONE_SHOT_RUN_ID
    plan = {
        "schema_version": "sno.inkling2_module_tap_capture_plan.v1",
        "one_shot_run_id": run_id,
        "protocol_id": module_tap.PROTOCOL_ID,
        "protocol_canonical_sha256": module_tap.PROTOCOL_CANONICAL_SHA256,
        "protocol_file_sha256": module_tap.PROTOCOL_FILE_SHA256,
        "model_id": observer.MODEL_ID,
        "model_directory_outside_git": "/synthetic/Inkling-2-Mini-oQ4e-mtp",
        "host": "Synthetic-Host.local",
        "platform": "Synthetic-platform-arm64",
        "python": "3.11.18",
        "tap_ids": list(TAP_IDS),
        "capture_visits": list(range(49)),
        "visit_state_count": 49,
        "vector_status_enum": list(module_tap.VECTOR_STATUS_ENUM),
        "degenerate_visit_policy": module_tap.DEGENERATE_VISIT_POLICY,
        "identical_prelude_visit_indices": [6, 18, 30],
        "determinism_check": {
            "checked": True,
            "tap_ids": list(TAP_IDS),
            "tap_visit_count": 145,
            "max_absolute_difference": 0.0,
            "passed": True,
        },
        "timings": {
            "model_load_seconds": 0.0,
            "determinism_seconds": 0.0,
            "generation_seconds": 0.0,
            "prompt_count": 741,
            "active_token_count": 12771,
            **counts,
        },
        "raw_payloads_persisted": False,
        "prompt_text_persisted": False,
        "hidden_states_persisted": False,
        "logits_persisted": False,
    }
    summary = {
        "schema_version": "sno.inkling2_module_tap_capture_summary.v1",
        "package_id": package_id,
        "one_shot_run_id": run_id,
        "model_id": observer.MODEL_ID,
        "group_count": 26,
        "visit_state_count": 49,
        "observed_visit_indices": list(range(49)),
        "tap_ids": list(TAP_IDS),
        "tap_visit_count_per_group": 145,
        **counts,
        "vector_status_counts": vector_status_counts,
        "capture_complete": True,
        "authorization_consumed": True,
        "replication_opened": False,
        "retry_under_same_protocol_authorized": False,
        "analysis_performed": False,
        "atlas_admission_established": False,
        "scientific_claim_ready": False,
        "evidence_stage": "E1",
        "claim_classification": (
            "full_model_capture_metadata_only_no_scientific_claim"
        ),
    }
    _write_json(package_dir / module_tap.PACKAGE_ROLES["plan"], plan)
    (package_dir / module_tap.PACKAGE_ROLES["vectors"]).write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    _write_json(package_dir / module_tap.PACKAGE_ROLES["summary"], summary)
    artifacts = {}
    for role in module_tap.ARTIFACT_ROLES:
        path = package_dir / module_tap.PACKAGE_ROLES[role]
        artifacts[role] = {
            "path": module_tap.PACKAGE_ROLES[role],
            "sha256": _file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
    manifest = {
        "schema_version": "sno.inkling2_module_tap_capture_manifest.v1",
        "package_id": package_id,
        "one_shot_run_id": run_id,
        "protocol_id": module_tap.PROTOCOL_ID,
        "protocol_canonical_sha256": module_tap.PROTOCOL_CANONICAL_SHA256,
        "created_at": "2026-12-27T00:00:00Z",
        "completed_at": "2026-12-27T00:00:01Z",
        "record_count": 26,
        "visit_state_count": 49,
        "tap_ids": list(TAP_IDS),
        "tap_visit_count_per_group": 145,
        **counts,
        "artifacts": artifacts,
        "complete": True,
        "atomic_publish": True,
        "manifest_written_last": True,
        "authorization_consumed": True,
        "replication_opened": False,
        "retry_under_same_protocol_authorized": False,
        "raw_payloads_persisted": False,
        "claims_not_supported": protocol["claims_not_supported"],
    }
    _write_json(package_dir / module_tap.PACKAGE_ROLES["manifest"], manifest)
    return {
        "plan": plan,
        "rows": rows,
        "summary": summary,
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Synthetic long-context module-tap/routing v2 package (fake runtime, no MLX).
# ---------------------------------------------------------------------------


HIDDEN_SIZE = 4
ROUTING_TOP_K = 8
ROUTING_NUM_EXPERTS = 128


def _load_cycle_metadata() -> dict[str, tuple[int, int, int]]:
    metadata: dict[str, tuple[int, int, int]] = {}
    for position, prompt_set_id in enumerate(PROMPT_SET_IDS):
        payload = json.loads(
            (
                REPO_ROOT
                / "protocols"
                / "prompt_sets"
                / f"{prompt_set_id}.json"
            ).read_text(encoding="utf-8")
        )
        for index, item in enumerate(payload["prompts"]):
            if position == 0:
                length = 1382
            elif index == 0:
                length = 1381
            elif index == 1:
                length = 1383
            else:
                length = 1382
            metadata[str(item["text"])] = (
                int(item["cycle_index"]),
                position,
                length,
            )
    return metadata


_CYCLE_METADATA = _load_cycle_metadata()


def _fake_processor_v2(*, text, padding, add_special_tokens):
    assert padding is False
    assert add_special_tokens is False
    rows = []
    for value in text:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        cycle_index, group_position, length = _CYCLE_METADATA[value]
        row = [digest[i % len(digest)] % 251 for i in range(length)]
        row[0] = cycle_index
        row[1] = group_position
        rows.append(row)
    return {"input_ids": np.asarray(rows, dtype=np.int64)}


class _FakeMLP:
    def __init__(self, layer_index: int) -> None:
        self.layer_index = layer_index
        self.calls = 0

    def route(self, x, x32=None):
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        row_sum = np.abs(arr.sum(axis=1))
        base = np.floor(row_sum * 100.0).astype(np.int64)
        offsets = (
            np.arange(ROUTING_TOP_K, dtype=np.int64) * 11
            + self.layer_index * 5
        ) % ROUTING_NUM_EXPERTS
        indices = (base[:, None] + offsets[None, :]) % ROUTING_NUM_EXPERTS
        weights = 1.0 + (
            (row_sum * 100.0)[:, None]
            + np.arange(ROUTING_TOP_K, dtype=np.float64)[None, :]
        ) % 7.0 * 0.1
        return indices.astype(np.int64), weights.astype(np.float64)

    def unreduced(self, x, x32, *, sorted_rows=False):
        if sorted_rows is not True:
            raise AssertionError(
                "FakeMLP.unreduced must be called sorted_rows=True"
            )
        self.calls += 1
        arr = np.asarray(x, dtype=np.float64)
        route_input = arr[:, -1, :] if arr.ndim == 3 else arr
        self.route(route_input, x32)
        return x * 0.5, x32 * 0.5, None


class _FakeLayer:
    def __init__(self, layer_index: int) -> None:
        self.layer_index = layer_index
        self.mlp = _FakeMLP(layer_index)
        self._post = self._post_impl
        self._post_compiled = self._post
        self._post_exact = self._post

    def _post_attn(self, out, gate, h_in, mlp_blocks, s2, messages=None):
        angle = 0.08 * float(self.layer_index + 1)
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)
        residual = np.asarray(out).copy()
        residual[..., 0] = (
            out[..., 0] * cos_angle - out[..., 1] * sin_angle
        )
        residual[..., 1] = (
            out[..., 0] * sin_angle + out[..., 1] * cos_angle
        )
        x = residual + 0.0625
        return residual, x, x, s2

    def _post_mlp(self, residual, z, zw, s3, h_in, rows):
        angle = 0.01 * float(self.layer_index + 1)
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)
        h_out = np.asarray(residual).copy()
        h_out[..., 0] = (
            residual[..., 0] * cos_angle - residual[..., 1] * sin_angle
        )
        h_out[..., 1] = (
            residual[..., 0] * sin_angle + residual[..., 1] * cos_angle
        )
        return h_out, s3

    def _post_impl(self, out, gate, h_in, mlp_blocks, s2, s3, messages=None):
        residual, x, x32, s2 = self._post_attn(
            out, gate, h_in, mlp_blocks, s2, messages
        )
        z, zw, rows = self.mlp.unreduced(x, x32, sorted_rows=True)
        h_out, s3 = self._post_mlp(residual, z, zw, s3, h_in, rows)
        return h_out, s2, s3

    def __call__(self, h, blocks, cache=None, bank=None, tau=None):
        result, _, _ = self._post_compiled(
            h, None, h, blocks, None, None, None
        )
        return result


class _FakeInklingModelV2:
    def __init__(self) -> None:
        self.calls = 0
        self.layers = [_FakeLayer(index) for index in range(24)]
        self.schedule = observer.build_visit_schedule()
        self.language_model = self._call

    def _prompt_signal(self, ids: np.ndarray) -> np.ndarray:
        batch, length = ids.shape
        cycle_index = int(ids[0, 0]) % 8
        group_position = int(ids[0, 1]) % 2
        theta = 2.0 * math.pi * float(cycle_index) / 8.0
        h = np.empty((batch, length, HIDDEN_SIZE), dtype=np.float32)
        h[..., 0] = math.cos(theta)
        h[..., 1] = math.sin(theta)
        h[..., 2] = 0.05 * float(group_position + 1)
        h[..., 3] = 0.02 * float(group_position + 1)
        return h

    def _call(self, input_ids, *, capture_layer_ids, return_hidden):
        assert capture_layer_ids == []
        assert return_hidden is True
        self.calls += 1
        ids = np.asarray(input_ids, dtype=np.int64)
        h = self._prompt_signal(ids)
        blocks = []
        for layer_index, _pass_index in self.schedule:
            h = self.layers[layer_index](h, blocks)
        return SimpleNamespace(hidden_states=[h * 0.5])


def _make_v2_args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        repo_root=REPO_ROOT,
        protocol=REPO_ROOT / module_tap_v2.PROTOCOL_PATH,
        model_dir=_make_model_dir(tmp_path),
        output_dir=tmp_path / "outside" / "package",
        attempt_receipt=tmp_path / "outside" / "attempt-receipt.json",
        failure_receipt=tmp_path / "outside" / "failure-receipt.json",
        authorize_inkling2_module_tap_capture_one_shot_v2=True,
    )


def _postprocess_long_context_package(package_dir: Path) -> None:
    roles = module_tap_v2.PACKAGE_ROLES
    plan = json.loads(
        (package_dir / roles["plan"]).read_text(encoding="utf-8")
    )
    summary = json.loads(
        (package_dir / roles["summary"]).read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (package_dir / roles["manifest"]).read_text(encoding="utf-8")
    )
    rows = [
        json.loads(line)
        for line in (package_dir / roles["visit_vectors"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    rows_by_id = {str(row["group_id"]): row for row in rows}

    def abstain(group_id: str, tap_id: str, visit_index: int) -> None:
        row = rows_by_id[group_id]
        tap = row["taps"][tap_id]
        key = str(visit_index)
        if tap["vector_status"][key] == "MEASURED_VECTOR":
            tap["vector_status"][key] = "ABSTAIN_IDENTICAL_UNIT_STATES"
            tap["vectors"][key] = None
            tap["scale_fit"][key] = None
            tap["measured_count"] -= 1
            tap["abstained_count"] += 1
            row["measured_vector_count"] -= 1
            row["abstained_vector_count"] += 1

    positive = "long_context_compass_cycle_v0"
    shuffled = "long_context_compass_cycle_shuffled_labels_v0"
    for tap_id in STATE_TAP_IDS:
        abstain(positive, tap_id, 0)
    abstain(positive, "visit_entry", 1)
    abstain(shuffled, "visit_entry", 0)

    measured_total = sum(row["measured_vector_count"] for row in rows)
    abstained_total = sum(row["abstained_vector_count"] for row in rows)
    not_applicable_total = sum(row["not_applicable_count"] for row in rows)
    assert (measured_total, abstained_total, not_applicable_total) == (
        285,
        5,
        4,
    )
    status_counts: dict[str, int] = {}
    for row in rows:
        for tap in row["taps"].values():
            for status in tap["vector_status"].values():
                status_counts[status] = status_counts.get(status, 0) + 1
    assert status_counts == {
        "MEASURED_VECTOR": 285,
        "ABSTAIN_IDENTICAL_UNIT_STATES": 5,
        "NOT_APPLICABLE_FINAL_READOUT": 4,
    }

    plan["timings"]["measured_vector_count"] = measured_total
    plan["timings"]["abstained_vector_count"] = abstained_total
    plan["timings"]["not_applicable_count"] = not_applicable_total
    summary["package_id"] = atlas.LONG_CONTEXT_TAP_PACKAGE_ID
    summary["measured_vector_count"] = measured_total
    summary["abstained_vector_count"] = abstained_total
    summary["not_applicable_count"] = not_applicable_total
    summary["vector_status_counts"] = dict(status_counts)
    manifest["package_id"] = atlas.LONG_CONTEXT_TAP_PACKAGE_ID
    manifest["measured_vector_count"] = measured_total
    manifest["abstained_vector_count"] = abstained_total
    manifest["not_applicable_count"] = not_applicable_total

    _write_json(package_dir / roles["plan"], plan)
    (package_dir / roles["visit_vectors"]).write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    _write_json(package_dir / roles["summary"], summary)
    artifacts = {}
    for role in module_tap_v2.ARTIFACT_ROLES:
        path = package_dir / roles[role]
        artifacts[role] = {
            "path": roles[role],
            "sha256": _file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
    manifest["artifacts"] = artifacts
    _write_json(package_dir / roles["manifest"], manifest)
    assert module_tap_v2.validate_capture_package_v2(
        package_dir=package_dir,
        protocol_path=REPO_ROOT / module_tap_v2.PROTOCOL_PATH,
        repo_root=REPO_ROOT,
    )["valid"] is True


def _write_synthetic_long_context_package(package_dir: Path) -> Path:
    args = _make_v2_args(package_dir.parent)
    fake_model = _FakeInklingModelV2()
    validation = module_tap_v2.run_capture_v2(
        args,
        model_loader=lambda _: (fake_model, _fake_processor_v2),
        state_converter=lambda state: state,
        input_converter=lambda array: array,
        model_directory_validator=_fake_directory_validator,
    )
    assert validation["valid"] is True
    assert validation["capture_executed"] is True
    assert validation["group_count"] == 2
    assert validation["prompt_count"] == 16
    assert validation["active_token_count"] == 22112
    assert validation["min_prompt_token_count"] == 1381
    assert validation["max_prompt_token_count"] == 1383
    assert validation["routing_observation_count"] == 768
    _postprocess_long_context_package(args.output_dir)
    if args.output_dir != package_dir:
        shutil.move(str(args.output_dir), str(package_dir))
    return package_dir


def _long_context_package_file_bindings(
    package_dir: Path,
) -> dict[str, Any]:
    bindings = {}
    for role in ("plan", "visit_vectors", "summary", "manifest"):
        name = module_tap_v2.PACKAGE_ROLES[role]
        path = package_dir / name
        bindings[role] = {
            "path": name,
            "sha256": _file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
    return bindings


# ---------------------------------------------------------------------------
# Shared setup fixture.
# ---------------------------------------------------------------------------


@pytest.fixture
def setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_package_dir: Path,
) -> SimpleNamespace:
    capture_rows = _read_capture_rows(capture_package_dir)

    aggregate_dir = tmp_path / "inkling2_package"
    payloads = _write_synthetic_v2_package(aggregate_dir, capture_rows)

    module_tap_dir = tmp_path / "module_tap_package"
    module_tap_payloads = _write_synthetic_module_tap_package(module_tap_dir)

    long_context_root = tmp_path / "long_context_capture"
    long_context_root.mkdir(parents=True, exist_ok=True)
    long_context_dir = _write_synthetic_long_context_package(
        long_context_root / "package"
    )

    v1_contract = _with_package_bindings(REAL_V1_CONTRACT, aggregate_dir)
    long_context_bindings = _long_context_package_file_bindings(
        long_context_dir
    )
    v4_contract = copy.deepcopy(REAL_V4_CONTRACT)
    v4_contract["aggregate_package_binding"]["package_file_bindings"] = (
        _with_package_bindings(REAL_V4_CONTRACT, aggregate_dir)[
            "aggregate_package_binding"
        ]["package_file_bindings"]
    )
    v4_contract["long_context_module_tap_routing_binding"][
        "package_file_bindings"
    ] = long_context_bindings
    monkeypatch.setattr(
        v1, "CONTRACT_CANONICAL_SHA256", canonical_json_sha256(v1_contract)
    )
    monkeypatch.setattr(
        atlas, "CONTRACT_CANONICAL_SHA256", canonical_json_sha256(v4_contract)
    )
    monkeypatch.setattr(
        atlas,
        "EXPECTED_LONG_CONTEXT_TAP_PACKAGE_FILE_BINDINGS",
        long_context_bindings,
    )

    temp_repo = tmp_path / "repo"
    _write_json(temp_repo / v1.CONTRACT_PATH, v1_contract)
    _write_json(temp_repo / atlas.CONTRACT_PATH, v4_contract)
    for source_path in (
        capture.PROTOCOL_PATH,
        ROSTER_PROTOCOL_PATH,
        module_tap.PROTOCOL_PATH,
        module_tap_v2.PROTOCOL_PATH,
        module_tap_v2.FAMILY_CONTRACT_PATH,
        Path(
            "protocols/prompt_sets/long_context_compass_cycle_v0.json"
        ),
        Path(
            "protocols/prompt_sets/"
            "long_context_compass_cycle_shuffled_labels_v0.json"
        ),
    ):
        target = temp_repo / source_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / source_path, target)

    catalog = build_inkling2_model_catalog()
    aggregate = v1.validate_inkling2_aggregate_package(
        aggregate_dir, contract=v1_contract
    )
    capture_package = v2.load_inkling2_capture_package(
        package_dir=capture_package_dir, repo_root=REPO_ROOT
    )
    module_tap_package = module_tap.load_inkling2_module_tap_package(
        package_dir=module_tap_dir, repo_root=REPO_ROOT
    )
    long_context_package = (
        module_tap_v2.load_inkling2_module_tap_package_v2(
            long_context_dir, repo_root=REPO_ROOT
        )
    )
    read_model = build_inkling2_model_atlas_v4_read_model(
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_package,
        contract=v4_contract,
        created_at="2026-12-27T00:00:00Z",
    )
    return SimpleNamespace(
        tmp_path=tmp_path,
        capture_package_dir=capture_package_dir,
        capture_package=capture_package,
        capture_rows=capture_rows,
        aggregate_dir=aggregate_dir,
        aggregate=aggregate,
        module_tap_dir=module_tap_dir,
        module_tap_package=module_tap_package,
        module_tap_payloads=module_tap_payloads,
        long_context_dir=long_context_dir,
        long_context_package=long_context_package,
        v1_contract=v1_contract,
        contract=v4_contract,
        catalog=catalog,
        read_model=read_model,
        payloads=payloads,
        temp_repo=temp_repo,
    )


def _validate(
    read_model: dict[str, Any], setup: SimpleNamespace
) -> dict[str, Any]:
    return validate_inkling2_model_atlas_v4_read_model(
        read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
        module_tap_package=setup.module_tap_package,
        long_context_module_tap_package=setup.long_context_package,
    )


def _validate_html(
    content: str, read_model: dict[str, Any], setup: SimpleNamespace
) -> dict[str, Any]:
    return validate_inkling2_model_atlas_v4_html(
        content,
        read_model=read_model,
        contract=setup.contract,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
        module_tap_package=setup.module_tap_package,
        long_context_module_tap_package=setup.long_context_package,
    )


def _write_valid_package(
    setup: SimpleNamespace, output_dir: Path
) -> dict[str, object]:
    return write_inkling2_model_atlas_v4_package(
        repo_root=REPO_ROOT,
        output_dir=output_dir,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
        module_tap_package=setup.module_tap_package,
        long_context_module_tap_package=setup.long_context_package,
        contract=setup.contract,
        created_at="2026-12-27T00:00:00Z",
    )


# ---------------------------------------------------------------------------
# Contract validation
# ---------------------------------------------------------------------------


def test_v4_contract_validates_and_is_fail_closed() -> None:
    validation = validate_inkling2_model_atlas_v4_contract(REAL_V4_CONTRACT)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["schema_version"] == (
        "sno.neural_atlas_inkling2_model_atlas_contract_validation.v4"
    )
    assert validation["contract_id"] == CONTRACT_ID
    assert validation["canonical_sha256"] == CONTRACT_CANONICAL_SHA256
    assert CONTRACT_CANONICAL_SHA256 == (
        "0658d840313b112f3565a38edf5f639a4b90255f20f894b48ffb182b79ce52ba"
    )
    assert REAL_V4_CONTRACT["schema_version"] == CONTRACT_SCHEMA_VERSION
    assert REAL_V4_CONTRACT["contract_id"] == CONTRACT_ID
    assert REAL_V4_CONTRACT["read_model_schema_version"] == (
        READ_MODEL_SCHEMA_VERSION
    )
    assert REAL_V4_CONTRACT["read_model_id"] == READ_MODEL_ID
    assert REAL_V4_CONTRACT["authority_state"] == "VIEW_ONLY"
    assert REAL_V4_CONTRACT["scientific_claim_ready"] is False
    assert REAL_V4_CONTRACT["raw_payloads_included"] is False
    assert REAL_V4_CONTRACT["research_recomputation_allowed"] is False
    assert REAL_V4_CONTRACT["live_model_connection_authorized"] is False
    assert REAL_V4_CONTRACT["model_load_authorized"] is False
    assert REAL_V4_CONTRACT["derived_diagnostics_allowed"] == [
        "loop_dynamics_from_stored_visit_vectors"
    ]
    assert REAL_V4_CONTRACT["required_top_level_fields"][-1] == (
        "long_context_module_tap_routing"
    )
    assert len(REAL_V4_CONTRACT["required_top_level_fields"]) == 38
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
    assert atlas.LONG_CONTEXT_TAP_PROTOCOL_ID == (
        "neural_geometry_inkling2_module_tap_capture_protocol_v2"
    )
    assert atlas.LONG_CONTEXT_TAP_PROTOCOL_CANONICAL_SHA256 == (
        "6a5d5898097a08be8188ebdff6f9b8de1df1a9da84912ba71ec4debb7285333b"
    )
    assert atlas.LONG_CONTEXT_TAP_PROTOCOL_FILE_SHA256 == (
        "597fb21ced5c4f954e5f90f89527fbcc0d4ec9aa179282bd46ebe7a9dd973030"
    )
    assert atlas.LONG_CONTEXT_TAP_PACKAGE_ID == (
        "inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530"
    )
    assert atlas.LONG_CONTEXT_TAP_ONE_SHOT_RUN_ID == (
        "pythia410m-inkling2-mini-module-tap-capture-20261227-v2"
    )
    assert atlas.LONG_CONTEXT_TAP_MEASURED_VECTOR_COUNT == 285
    assert atlas.LONG_CONTEXT_TAP_ABSTAINED_VECTOR_COUNT == 5
    assert atlas.LONG_CONTEXT_TAP_NOT_APPLICABLE_COUNT == 4
    assert atlas.LONG_CONTEXT_TAP_ACTIVE_TOKEN_COUNT == 22112
    assert atlas.LONG_CONTEXT_TAP_PACKAGE_ROLE_FILE_NAMES == {
        "plan": "inkling2_module_tap_capture_plan.json",
        "visit_vectors": "inkling2_module_tap_capture_visit_vectors.jsonl",
        "summary": "inkling2_module_tap_capture_summary.json",
        "manifest": "inkling2_module_tap_capture_manifest.json",
    }
    assert EXPECTED_LONG_CONTEXT_TAP_PACKAGE_FILE_BINDINGS["plan"][
        "size_bytes"
    ] == 6542
    assert EXPECTED_LONG_CONTEXT_TAP_PACKAGE_FILE_BINDINGS["visit_vectors"][
        "size_bytes"
    ] == 237066
    assert EXPECTED_LONG_CONTEXT_TAP_PACKAGE_FILE_BINDINGS["summary"][
        "size_bytes"
    ] == 1336
    assert EXPECTED_LONG_CONTEXT_TAP_PACKAGE_FILE_BINDINGS["manifest"][
        "size_bytes"
    ] == 2729
    assert EXPECTED_LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING[
        "attention_kind_visit_counts"
    ] == {"sliding_window": 40, "full_attention": 8}
    assert EXPECTED_LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING[
        "attention_kind_full_coverage_visit_counts"
    ] == {"sliding_window": 38, "full_attention": 8}
    assert "routing_recomputation" in REAL_V4_CONTRACT[
        "renderer_permissions"
    ]["forbidden"]

    mutated = deepcopy(REAL_V4_CONTRACT)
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
    mutated["module_tap_package_binding"]["authorization_consumed"] = False
    mutated["module_tap_package_binding"][
        "retry_under_same_protocol_authorized"
    ] = True
    mutated["module_tap_package_binding"]["replication_opened"] = True
    mutated["module_tap_package_binding"]["measured_vector_count"] = 0
    mutated["module_tap_package_binding"]["abstained_vector_count"] = 0
    mutated["module_tap_package_binding"]["not_applicable_count"] = 0
    mutated["module_tap_package_binding"]["tap_ids"] = ["visit_entry"]
    mutated["module_tap_package_binding"]["package_file_bindings"]["plan"][
        "sha256"
    ] = "0" * 64
    mutated["module_tap_package_binding"]["package_file_bindings"][
        "visit_vectors"
    ]["size_bytes"] = 0
    mutated["module_tap_diagnostics_binding"]["gate_effect"] = "gate_changes"
    mutated["module_tap_diagnostics_binding"]["claim_upgrade"] = True
    mutated["module_tap_diagnostics_binding"]["diagnostic_only"] = False
    mutated["module_tap_diagnostics_binding"][
        "attention_kind_full_coverage_visit_counts"
    ] = {"sliding_window": 40, "full_attention": 8}
    mutated["module_tap_diagnostics_binding"][
        "cross_tap_identity_compared_visit_count"
    ] = 48
    mutated["module_tap_diagnostics_binding"][
        "cross_tap_identity_excluded_visits"
    ] = []
    mutated["long_context_module_tap_routing_binding"][
        "package_id"
    ] = "tampered-package"
    mutated["long_context_module_tap_routing_binding"][
        "authorization_consumed"
    ] = False
    mutated["long_context_module_tap_routing_binding"][
        "retry_under_same_protocol_authorized"
    ] = True
    mutated["long_context_module_tap_routing_binding"][
        "replication_opened"
    ] = True
    mutated["long_context_module_tap_routing_binding"][
        "prompt_family_id"
    ] = "tampered"
    mutated["long_context_module_tap_routing_binding"][
        "prompt_count"
    ] = 8
    mutated["long_context_module_tap_routing_binding"][
        "measured_vector_count"
    ] = 0
    mutated["long_context_module_tap_routing_binding"][
        "abstained_vector_count"
    ] = 0
    mutated["long_context_module_tap_routing_binding"][
        "not_applicable_count"
    ] = 0
    mutated["long_context_module_tap_routing_binding"][
        "routing_observation_count"
    ] = 0
    mutated["long_context_module_tap_routing_binding"][
        "tap_ids"
    ] = ["visit_entry"]
    mutated["long_context_module_tap_routing_binding"][
        "package_file_bindings"
    ]["plan"]["sha256"] = "0" * 64
    mutated["long_context_module_tap_routing_binding"][
        "package_file_bindings"
    ]["visit_vectors"]["size_bytes"] = 0
    mutated["long_context_module_tap_diagnostics_binding"][
        "gate_effect"
    ] = "gate_changes"
    mutated["long_context_module_tap_diagnostics_binding"][
        "claim_upgrade"
    ] = True
    mutated["long_context_module_tap_diagnostics_binding"][
        "diagnostic_only"
    ] = False
    mutated["long_context_module_tap_diagnostics_binding"][
        "cross_tap_identity_compared_visit_count"
    ] = 48
    mutated["long_context_module_tap_diagnostics_binding"][
        "cross_tap_identity_excluded_visits"
    ] = []
    mutated["long_context_module_tap_diagnostics_binding"][
        "attention_kind_full_coverage_visit_counts"
    ] = {"sliding_window": 40, "full_attention": 8}
    mutated["long_context_module_tap_diagnostics_binding"][
        "context_length_summary"
    ]["sliding_window_size"] = 2048
    mutated["renderer_permissions"]["forbidden"] = [
        item
        for item in mutated["renderer_permissions"]["forbidden"]
        if item
        not in (
            "loop_dynamics_recomputation",
            "module_tap_recomputation",
            "routing_recomputation",
        )
    ]
    mutated["model_binding"]["hidden_size"] = 1
    mutated["catalog_canonical_sha256"] = "0" * 64
    mutated["required_visit_fields"] = []
    mutated["required_top_level_fields"] = []
    mutated["prohibited_keys"] = ["prompt_text"]
    drift = validate_inkling2_model_atlas_v4_contract(mutated)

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
        "invalid_contract_field:module_tap_package_binding.authorization_consumed"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:long_context_module_tap_routing_binding.package_id"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:long_context_module_tap_routing_binding.package_file_bindings"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:long_context_module_tap_diagnostics_binding.gate_effect"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:long_context_module_tap_diagnostics_binding.attention_kind_full_coverage_visit_counts"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:long_context_module_tap_diagnostics_binding.context_length_summary"
        in drift["errors"]
    )
    assert (
        "invalid_contract_field:renderer_permissions.forbidden"
        in drift["errors"]
    )
    assert "catalog_canonical_digest_mismatch" in drift["errors"]
    assert "contract_canonical_digest_mismatch" in drift["errors"]


def test_v4_contract_rejects_individual_field_tampering() -> None:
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
        lambda c: c["module_tap_package_binding"].__setitem__(
            "protocol_id", "tampered"
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "protocol_path", "tampered.json"
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "protocol_canonical_sha256", "0" * 64
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "protocol_file_sha256", "0" * 64
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "package_id", "tampered-package"
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "authorization_flag", "--authorize-everything"
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "reserved_run_id", "tampered-run"
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "tap_visit_count_per_group", 100
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "group_count", 25
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "visit_state_count", 48
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "vector_status_counts", {"MEASURED_VECTOR": 3746}
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "evidence_stage", "E2"
        ),
        lambda c: c["module_tap_package_binding"].__setitem__(
            "claim_classification", "tampered"
        ),
        lambda c: c["module_tap_package_binding"][
            "package_file_bindings"
        ]["summary"].__setitem__("sha256", "0" * 64),
        lambda c: c["module_tap_package_binding"][
            "package_file_bindings"
        ]["manifest"].__setitem__("size_bytes", 1),
        lambda c: c["module_tap_package_binding"][
            "package_file_bindings"
        ].pop("manifest"),
        lambda c: c["module_tap_diagnostics_binding"].__setitem__(
            "schema_version", "tampered"
        ),
        lambda c: c["module_tap_diagnostics_binding"].__setitem__(
            "diagnostic_only", False
        ),
        lambda c: c["module_tap_diagnostics_binding"].__setitem__(
            "claim_upgrade", True
        ),
        lambda c: c["module_tap_diagnostics_binding"].__setitem__(
            "gate_effect", "gate_changes"
        ),
        lambda c: c["module_tap_diagnostics_binding"].__setitem__(
            "source_binding_id", "binding_other"
        ),
        lambda c: c["module_tap_diagnostics_binding"].__setitem__(
            "attention_kind_visit_counts",
            {"sliding_window": 39, "full_attention": 8},
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "protocol_id", "tampered"
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "protocol_path", "tampered.json"
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "protocol_canonical_sha256", "0" * 64
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "protocol_file_sha256", "0" * 64
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "package_id", "tampered-package"
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "authorization_flag", "--authorize-everything"
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "reserved_run_id", "tampered-run"
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "prompt_family_id", "tampered-family"
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "prompt_count", 8
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "group_count", 1
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "visit_state_count", 48
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "active_token_count", 1024
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "min_prompt_token_count", 1000
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "max_prompt_token_count", 2048
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "sliding_window_size", 2048
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "all_prompts_exceed_sliding_window", False
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "tap_ids", ["visit_entry"]
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "tap_visit_count_per_group", 145
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "measured_vector_count", 290
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "abstained_vector_count", 0
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "not_applicable_count", 0
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "vector_status_counts", {"MEASURED_VECTOR": 285}
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "routing_observation_count", 0
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "authorization_consumed", False
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "retry_under_same_protocol_authorized", True
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "replication_opened", True
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "evidence_stage", "E2"
        ),
        lambda c: c["long_context_module_tap_routing_binding"].__setitem__(
            "claim_classification", "tampered"
        ),
        lambda c: c["long_context_module_tap_routing_binding"][
            "package_file_bindings"
        ]["plan"].__setitem__("sha256", "0" * 64),
        lambda c: c["long_context_module_tap_routing_binding"][
            "package_file_bindings"
        ]["manifest"].__setitem__("size_bytes", 1),
        lambda c: c["long_context_module_tap_routing_binding"][
            "package_file_bindings"
        ].pop("summary"),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "schema_version", "tampered"
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "diagnostic_only", False
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "claim_upgrade", True
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "gate_effect", "gate_changes"
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "source_binding_id", "binding_other"
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "group_count", 1
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "prompt_count", 8
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "state_tap_ids", ["visit_entry"]
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "routing_tap_id", "tampered"
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "routing_visit_count", 49
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "routing_top_k", 4
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "routing_num_experts", 64
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "subblock_visit_count", 49
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "subblock_transition_count", 147
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "loop_pass_layer_count", 6
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "identical_prelude_visit_indices", []
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "cross_tap_identity_compared_visit_count", 48
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "cross_tap_identity_excluded_visits", []
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "attention_kind_visit_counts",
            {"sliding_window": 39, "full_attention": 8},
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"].__setitem__(
            "attention_kind_full_coverage_visit_counts",
            {"sliding_window": 39, "full_attention": 8},
        ),
        lambda c: c["long_context_module_tap_diagnostics_binding"][
            "context_length_summary"
        ].__setitem__("prompt_count", 8),
        lambda c: c["long_context_module_tap_diagnostics_binding"][
            "context_length_summary"
        ].__setitem__("sliding_window_size", 2048),
        lambda c: c["long_context_module_tap_diagnostics_binding"][
            "context_length_summary"
        ].__setitem__("all_prompts_exceed_sliding_window", False),
        lambda c: c["loop_dynamics_binding"].__setitem__(
            "diagnostic_only", False
        ),
        lambda c: c["renderer_permissions"]["forbidden"].remove(
            "loop_dynamics_recomputation"
        ),
        lambda c: c["renderer_permissions"]["forbidden"].remove(
            "module_tap_recomputation"
        ),
        lambda c: c["renderer_permissions"]["forbidden"].remove(
            "routing_recomputation"
        ),
        lambda c: c.__setitem__("claims_not_supported", []),
        lambda c: c.__setitem__("claim_boundary", "  "),
        lambda c: c.__setitem__("package_file_set", ["index.html"]),
        lambda c: c.__setitem__("package_roles", {}),
    ]
    for mutate in single_field_mutations:
        mutated = deepcopy(REAL_V4_CONTRACT)
        mutate(mutated)
        report = validate_inkling2_model_atlas_v4_contract(mutated)
        assert report["valid"] is False, mutated
        assert "contract_canonical_digest_mismatch" in report["errors"]


# ---------------------------------------------------------------------------
# Long-context package ingestion
# ---------------------------------------------------------------------------


def test_long_context_package_loader_and_tamper_rejection(
    setup: SimpleNamespace,
) -> None:
    loaded = setup.long_context_package
    assert loaded["schema_version"] == (
        "sno.inkling2_module_tap_capture_ingestion.v2"
    )
    assert loaded["valid"] is True
    assert loaded["package_id"] == atlas.LONG_CONTEXT_TAP_PACKAGE_ID
    assert loaded["one_shot_run_id"] == atlas.LONG_CONTEXT_TAP_ONE_SHOT_RUN_ID
    assert loaded["protocol_id"] == atlas.LONG_CONTEXT_TAP_PROTOCOL_ID
    assert loaded["protocol_canonical_sha256"] == (
        atlas.LONG_CONTEXT_TAP_PROTOCOL_CANONICAL_SHA256
    )
    assert loaded["validation_report"]["valid"] is True
    assert loaded["validation_report"]["measured_vector_count"] == 285
    assert loaded["validation_report"]["abstained_vector_count"] == 5
    assert loaded["validation_report"]["not_applicable_count"] == 4
    assert loaded["validation_report"]["vector_status_counts"] == {
        "MEASURED_VECTOR": 285,
        "ABSTAIN_IDENTICAL_UNIT_STATES": 5,
        "NOT_APPLICABLE_FINAL_READOUT": 4,
    }
    assert loaded["validation_report"]["routing_observation_count"] == 768
    assert loaded["validation_report"]["prompt_count"] == 16
    assert loaded["validation_report"]["active_token_count"] == 22112
    assert loaded["validation_report"]["min_prompt_token_count"] == 1381
    assert loaded["validation_report"]["max_prompt_token_count"] == 1383
    assert loaded["validation_report"]["all_prompts_exceed_sliding_window"] is True
    assert loaded["validation_report"]["authorization_consumed"] is True
    assert loaded["validation_report"]["replication_opened"] is False
    assert loaded["validation_report"]["scientific_claim_ready"] is False
    assert set(loaded["payloads"]) == {
        "plan",
        "rows",
        "summary",
        "manifest",
    }
    assert len(loaded["payloads"]["rows"]) == 2
    assert set(loaded["files"]) == {
        "plan",
        "visit_vectors",
        "summary",
        "manifest",
    }

    vector_tamper = setup.tmp_path / "long-context-vector-tamper"
    shutil.copytree(setup.long_context_dir, vector_tamper)
    vectors_path = (
        vector_tamper / module_tap_v2.PACKAGE_ROLES["visit_vectors"]
    )
    rows = [
        json.loads(line)
        for line in vectors_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows[0]["taps"]["post_mlp"]["vectors"]["2"][0] += 0.25
    vectors_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        module_tap_v2.load_inkling2_module_tap_package_v2(
            vector_tamper, repo_root=REPO_ROOT
        )

    extra_file = setup.tmp_path / "long-context-extra-file"
    shutil.copytree(setup.long_context_dir, extra_file)
    (extra_file / "extra.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError):
        module_tap_v2.load_inkling2_module_tap_package_v2(
            extra_file, repo_root=REPO_ROOT
        )


# ---------------------------------------------------------------------------
# Read model
# ---------------------------------------------------------------------------


def test_read_model_maps_all_layers_visits_module_taps_and_long_context(
    setup: SimpleNamespace,
) -> None:
    read_model = setup.read_model
    validation = _validate(read_model, setup)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert validation["read_model_id"] == READ_MODEL_ID
    assert validation["layer_count"] == 24
    assert validation["visit_state_count"] == 49
    assert validation["captured_visit_count"] == 49
    assert validation["not_measured_visit_count"] == 0
    assert validation["g5_cell_count"] == 9
    assert validation["module_tap_measured_vector_count"] == 3746
    assert validation["module_tap_abstained_vector_count"] == 24
    assert validation["long_context_prompt_count"] == 16
    assert validation["long_context_measured_vector_count"] == 285
    assert validation["long_context_abstained_vector_count"] == 5
    assert validation["long_context_routing_observation_count"] == 768
    assert validation["long_context_sliding_window_active"] is True
    assert validation["long_context_unique_experts_total"] > 0
    assert validation["subblock_visit_count"] == 48
    assert validation["loop_pass_layer_count"] == 12
    assert validation["cross_tap_identity_identical"] is True
    assert validation["source_binding_count"] == 91
    assert validation["authority_state"] == "VIEW_ONLY"
    assert validation["scientific_claim_ready"] is False

    assert set(read_model) == EXPECTED_TOP_LEVEL_KEYS
    assert len(read_model) == 39
    assert read_model["schema_version"] == READ_MODEL_SCHEMA_VERSION
    assert read_model["read_model_id"] == READ_MODEL_ID
    assert read_model["contract_ref"]["contract_id"] == CONTRACT_ID
    assert read_model["contract_ref"]["path"] == str(CONTRACT_PATH)
    assert read_model["contract_ref"]["canonical_sha256"] == (
        canonical_json_sha256(setup.contract)
    )
    assert read_model["authority_state"] == "VIEW_ONLY"
    assert read_model["scientific_claim_ready"] is False
    assert read_model["raw_payloads_included"] is False
    assert read_model["research_recomputation_performed"] is False

    assert len(read_model["layers"]) == 24
    assert len(read_model["visits"]) == 49
    assert all(
        visit["evidence_state"] == "MEASURED_AGGREGATE_PRESENT"
        for visit in read_model["visits"][1:]
    )
    assert read_model["visit_coverage"]["captured_count"] == 49
    assert read_model["visit_coverage"]["not_measured_count"] == 0

    # v3 module-tap sections are preserved exactly.
    module_tap_section = read_model["module_tap_package"]
    assert module_tap_section["package_id"] == MODULE_TAP_PACKAGE_ID
    assert module_tap_section["one_shot_run_id"] == MODULE_TAP_ONE_SHOT_RUN_ID
    assert module_tap_section["measured_vector_count"] == 3746
    assert module_tap_section["abstained_vector_count"] == 24
    assert module_tap_section["not_applicable_count"] == 52
    v1_diagnostics = read_model["module_tap_diagnostics"]
    assert v1_diagnostics["schema_version"] == (
        "sno.inkling2_module_tap_diagnostics.v1"
    )
    assert v1_diagnostics["counts"]["measured_vector_count"] == 3746
    assert v1_diagnostics["counts"]["abstained_vector_count"] == 24
    assert v1_diagnostics["counts"]["identical_prelude_identical_by_tap"] == {
        "visit_entry": True,
        "post_attention": False,
        "post_mlp": False,
    }

    # Long-context package section.
    long_context = read_model["long_context_module_tap_routing"]
    assert set(long_context) == {"package", "diagnostics"}
    package = long_context["package"]
    assert package["package_id"] == atlas.LONG_CONTEXT_TAP_PACKAGE_ID
    assert package["one_shot_run_id"] == atlas.LONG_CONTEXT_TAP_ONE_SHOT_RUN_ID
    assert package["protocol_id"] == atlas.LONG_CONTEXT_TAP_PROTOCOL_ID
    assert package["protocol_canonical_sha256"] == (
        atlas.LONG_CONTEXT_TAP_PROTOCOL_CANONICAL_SHA256
    )
    assert package["protocol_file_sha256"] == (
        atlas.LONG_CONTEXT_TAP_PROTOCOL_FILE_SHA256
    )
    assert package["prompt_family_id"] == (
        "inkling2_long_context_compass_cycle_v1"
    )
    assert package["prompt_count"] == 16
    assert package["group_count"] == 2
    assert package["visit_state_count"] == 49
    assert package["active_token_count"] == 22112
    assert package["min_prompt_token_count"] == 1381
    assert package["max_prompt_token_count"] == 1383
    assert package["sliding_window_size"] == 1024
    assert package["all_prompts_exceed_sliding_window"] is True
    assert package["tap_ids"] == [
        "visit_entry",
        "post_attention",
        "post_mlp",
        "moe_routing",
    ]
    assert package["tap_visit_count_per_group"] == 193
    assert package["measured_vector_count"] == 285
    assert package["abstained_vector_count"] == 5
    assert package["not_applicable_count"] == 4
    assert package["vector_status_counts"] == {
        "MEASURED_VECTOR": 285,
        "ABSTAIN_IDENTICAL_UNIT_STATES": 5,
        "NOT_APPLICABLE_FINAL_READOUT": 4,
    }
    assert package["routing_observation_count"] == 768
    assert package["authorization_consumed"] is True
    assert package["retry_under_same_protocol_authorized"] is False
    assert package["replication_opened"] is False
    assert package["evidence_stage"] == "E1"
    assert package["claim_classification"] == (
        "long_context_module_tap_and_routing_capture_metadata_only_no_scientific_claim"
    )
    assert package["source_package_path_outside_git"] == str(
        setup.long_context_dir.resolve()
    )
    assert package["source_binding_id"] == (
        atlas.LONG_CONTEXT_TAP_PACKAGE_BINDING_ID
    )

    diagnostics = long_context["diagnostics"]
    assert diagnostics["schema_version"] == (
        "sno.inkling2_module_tap_diagnostics.v2"
    )
    assert diagnostics["diagnostic_only"] is True
    assert diagnostics["claim_upgrade"] is False
    assert diagnostics["gate_effect"] == "none"
    assert diagnostics["group_count"] == 2
    assert diagnostics["visit_state_count"] == 49
    assert diagnostics["state_tap_ids"] == list(STATE_TAP_IDS)
    assert diagnostics["routing_tap_id"] == ROUTING_TAP_ID
    assert diagnostics["source_package_id"] == atlas.LONG_CONTEXT_TAP_PACKAGE_ID
    assert diagnostics["source_one_shot_run_id"] == (
        atlas.LONG_CONTEXT_TAP_ONE_SHOT_RUN_ID
    )
    assert diagnostics["source_protocol_id"] == (
        atlas.LONG_CONTEXT_TAP_PROTOCOL_ID
    )
    assert diagnostics["counts"]["measured_vector_count"] == 285
    assert diagnostics["counts"]["abstained_vector_count"] == 5
    assert diagnostics["counts"]["not_applicable_count"] == 4
    assert diagnostics["counts"]["routing_observation_count"] == 768
    assert diagnostics["counts"]["subblock_visit_count"] == 48
    assert diagnostics["counts"]["subblock_transition_count"] == 144
    assert diagnostics["counts"]["loop_pass_layer_count"] == 12
    assert diagnostics["counts"]["cross_tap_identity_identical"] is True
    assert diagnostics["counts"]["identical_prelude_identical_by_tap"] == {
        "visit_entry": False,
        "post_attention": False,
        "post_mlp": False,
    }
    context = diagnostics["context_length_summary"]
    assert context["prompt_count"] == 16
    assert context["min_prompt_token_count"] == 1381
    assert context["max_prompt_token_count"] == 1383
    assert context["total_active_token_count"] == 22112
    assert context["sliding_window_size"] == 1024
    assert context["sliding_window_exceeded_prompt_count"] == 16
    assert context["all_prompts_exceed_sliding_window"] is True
    assert len(context["per_group"]) == 2

    prelude = diagnostics["identical_prelude_check"]
    for tap_id in STATE_TAP_IDS:
        assert prelude[tap_id]["visit_indices"] == [6, 18, 30]
        assert prelude[tap_id]["group_count"] == 2
        assert prelude[tap_id]["excluded_group_count"] == 0
        assert prelude[tap_id]["identical"] is False

    cross_tap = diagnostics["cross_tap_identity_check"]
    assert cross_tap["identical"] is True
    assert cross_tap["max_absolute_difference"] == 0.0
    assert cross_tap["compared_visit_count"] == 45
    assert cross_tap["excluded_visit_indices"] == [17, 29, 47]
    assert len(cross_tap["per_visit"]) == 45

    attention = {
        entry["attention_kind"]: entry
        for entry in diagnostics["attention_kind_summary"]
    }
    assert attention["sliding_window"]["visit_count"] == 40
    assert attention["sliding_window"]["full_coverage_visit_count"] == 38
    assert attention["sliding_window"]["partial_coverage_visit_indices"] == [
        0,
        1,
    ]
    assert attention["full_attention"]["visit_count"] == 8
    assert attention["full_attention"]["full_coverage_visit_count"] == 8
    assert attention["full_attention"]["partial_coverage_visit_indices"] == []

    assert len(diagnostics["subblock_transitions"]) == 48
    for entry in diagnostics["subblock_transitions"]:
        assert len(entry["transitions"]) == 3
    assert len(diagnostics["loop_pass_transitions"]) == 12
    assert [entry["layer_index"] for entry in diagnostics["loop_pass_transitions"]] == list(range(6, 18))

    routing = diagnostics["routing_summary"]
    assert routing["schema_version"] == "sno.inkling2_moe_routing_diagnostics.v1"
    assert routing["top_k"] == 8
    assert routing["num_experts"] == 128
    assert routing["group_count"] == 2
    assert routing["visit_count"] == 48
    assert routing["diagnostic_only"] is True
    assert routing["claim_upgrade"] is False
    assert routing["gate_effect"] == "none"
    assert len(routing["per_visit"]) == 48
    routing_union: set[int] = set()
    for entry in routing["per_visit"]:
        assert entry["prompt_observation_count"] == 16
        assert len(entry["selection_counts"]) == 128
        assert sum(entry["selection_counts"]) == 16 * 8
        assert len(entry["selection_share"]) == 128
        assert len(entry["mean_router_weight"]) == 128
        assert len(entry["top_experts"]) == 10
        for index, count in enumerate(entry["selection_counts"]):
            if count > 0:
                routing_union.add(index)
    assert routing["all_visit_columns"]["unique_expert_count_min"] == min(
        entry["unique_expert_count"] for entry in routing["per_visit"]
    )
    assert routing["all_visit_columns"]["unique_expert_count_max"] == max(
        entry["unique_expert_count"] for entry in routing["per_visit"]
    )

    # Lineage, artifacts, bindings, ledger, blockers, limitations.
    assert len(read_model["lineage_nodes"]) == 12
    assert len(read_model["lineage_edges"]) == 12
    assert len(read_model["source_artifacts"]) == 18
    assert len(read_model["source_bindings"]) == 91
    assert len(read_model["failure_ledger"]) == 10
    assert len(read_model["blockers"]) == 12
    assert len(read_model["limitations"]) == 15

    node_ids = [node["artifact_id"] for node in read_model["lineage_nodes"]]
    assert atlas.LONG_CONTEXT_TAP_PROTOCOL_ID in node_ids
    assert atlas.LONG_CONTEXT_TAP_PACKAGE_ID in node_ids
    assert atlas.LONG_CONTEXT_TAP_DIAGNOSTICS_ARTIFACT_ID in node_ids
    nodes_by_id = {
        node["artifact_id"]: node for node in read_model["lineage_nodes"]
    }
    assert nodes_by_id[atlas.LONG_CONTEXT_TAP_PROTOCOL_ID][
        "artifact_kind"
    ] == "EXECUTION_PROTOCOL"
    assert nodes_by_id[atlas.LONG_CONTEXT_TAP_PROTOCOL_ID][
        "schema_version"
    ] == "sno.neural_geometry_inkling2_module_tap_capture_protocol.v2"
    assert nodes_by_id[atlas.LONG_CONTEXT_TAP_PROTOCOL_ID][
        "evidence_class"
    ] == "PAYLOAD_FREE_PREEXECUTION_FULL_MODEL_OBSERVER_CAPTURE_PROTOCOL"
    assert nodes_by_id[atlas.LONG_CONTEXT_TAP_PROTOCOL_ID][
        "evidence_maturity"
    ] == "CONTRACT"
    assert nodes_by_id[atlas.LONG_CONTEXT_TAP_PROTOCOL_ID][
        "gate_outcome"
    ] == "NOT_RUN"
    assert nodes_by_id[atlas.LONG_CONTEXT_TAP_PROTOCOL_ID][
        "claim_classification"
    ] == (
        "preexecution_capture_protocol_not_model_measurement_or_scientific_"
        "evidence"
    )
    package_node = nodes_by_id[atlas.LONG_CONTEXT_TAP_PACKAGE_ID]
    assert package_node["artifact_kind"] == (
        "LONG_CONTEXT_MODULE_TAP_ROUTING_CAPTURE_PACKAGE"
    )
    assert package_node["schema_version"] == (
        "sno.inkling2_module_tap_capture_manifest.v2"
    )
    assert package_node["evidence_class"] == (
        "INKLING2_LONG_CONTEXT_MODULE_TAP_ROUTING_CAPTURE"
    )
    assert package_node["gate_outcome"] == "PASS"
    assert package_node["evidence_maturity"] == "EXPLORATORY_MODEL"
    assert package_node["canonical_sha256"] == canonical_json_sha256(
        setup.long_context_package["payloads"]["manifest"]
    )
    assert package_node["claim_classification"] == (
        setup.long_context_package["payloads"]["summary"][
            "claim_classification"
        ]
    )
    diagnostics_node = nodes_by_id[
        atlas.LONG_CONTEXT_TAP_DIAGNOSTICS_ARTIFACT_ID
    ]
    assert diagnostics_node["artifact_kind"] == "MODULE_TAP_ROUTING_DIAGNOSTICS"
    assert diagnostics_node["schema_version"] == (
        "sno.inkling2_module_tap_diagnostics.v2"
    )
    assert diagnostics_node["evidence_class"] == (
        "INKLING2_LONG_CONTEXT_MODULE_TAP_ROUTING_DIAGNOSTICS"
    )
    assert diagnostics_node["gate_outcome"] == "PASS"
    assert diagnostics_node["evidence_maturity"] == "EXPLORATORY_MODEL"
    assert diagnostics_node["claim_classification"] == (
        "module_tap_diagnostics_descriptive_only_no_scientific_claim"
    )
    assert diagnostics_node["canonical_sha256"] == canonical_json_sha256(
        diagnostics
    )

    edge_triples = [
        (edge["from_artifact_id"], edge["to_artifact_id"], edge["relation"])
        for edge in read_model["lineage_edges"]
    ]
    assert (
        atlas.LONG_CONTEXT_TAP_PROTOCOL_ID,
        atlas.LONG_CONTEXT_TAP_PACKAGE_ID,
        "GENERATES",
    ) in edge_triples
    assert (
        atlas.LONG_CONTEXT_TAP_PACKAGE_ID,
        atlas.LONG_CONTEXT_TAP_DIAGNOSTICS_ARTIFACT_ID,
        "GENERATES",
    ) in edge_triples
    assert (
        setup.catalog["catalog_id"],
        atlas.LONG_CONTEXT_TAP_DIAGNOSTICS_ARTIFACT_ID,
        "VALIDATES",
    ) in edge_triples

    artifacts_by_id = {
        artifact["artifact_id"]: artifact
        for artifact in read_model["source_artifacts"]
    }
    assert artifacts_by_id["inkling2_long_context_module_tap_plan"][
        "role"
    ] == "long_context_module_tap_plan"
    assert artifacts_by_id["inkling2_long_context_module_tap_vectors"][
        "role"
    ] == "long_context_module_tap_vectors"
    assert artifacts_by_id["inkling2_long_context_module_tap_summary"][
        "role"
    ] == "long_context_module_tap_summary"
    assert artifacts_by_id["inkling2_long_context_module_tap_manifest"][
        "role"
    ] == "long_context_module_tap_manifest"

    bindings_by_id = {
        binding["source_binding_id"]: binding
        for binding in read_model["source_bindings"]
    }
    package_binding = bindings_by_id[
        atlas.LONG_CONTEXT_TAP_PACKAGE_BINDING_ID
    ]
    assert package_binding["artifact_id"] == (
        "inkling2_long_context_module_tap_manifest"
    )
    assert package_binding["canonical_sha256"] == (
        setup.long_context_package["files"]["manifest"]["canonical_sha256"]
    )
    assert package_binding["json_pointer"] == "/package_id"
    assert package_binding["evidence_class"] == (
        "INKLING2_LONG_CONTEXT_MODULE_TAP_ROUTING_CAPTURE"
    )
    assert package_binding["claim_classification"] == (
        setup.long_context_package["payloads"]["summary"][
            "claim_classification"
        ]
    )
    assert package_binding["rendered_fields"] == [
        "package_id",
        "one_shot_run_id",
        "protocol_id",
        "prompt_count",
        "active_token_count",
        "measured_vector_count",
        "abstained_vector_count",
        "not_applicable_count",
        "routing_observation_count",
        "authorization_consumed",
        "replication_opened",
    ]
    diagnostics_binding = bindings_by_id[
        atlas.LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING_ID
    ]
    assert diagnostics_binding["artifact_id"] == (
        "inkling2_long_context_module_tap_vectors"
    )
    assert diagnostics_binding["canonical_sha256"] == (
        setup.long_context_package["files"]["visit_vectors"][
            "canonical_sha256"
        ]
    )
    assert diagnostics_binding["json_pointer"] == "/0/taps"
    assert diagnostics_binding["evidence_class"] == (
        "INKLING2_LONG_CONTEXT_MODULE_TAP_ROUTING_DIAGNOSTICS"
    )
    assert diagnostics_binding["claim_classification"] == (
        "module_tap_diagnostics_descriptive_only_no_scientific_claim"
    )
    assert diagnostics_binding["rendered_fields"] == [
        "context_length_summary",
        "subblock_transitions",
        "loop_pass_transitions",
        "identical_prelude_check",
        "cross_tap_identity_check",
        "attention_kind_summary",
        "routing_summary",
    ]
    assert bindings_by_id["binding_model_atlas_contract"][
        "artifact_id"
    ] == CONTRACT_ID
    assert bindings_by_id["binding_model_atlas_contract"][
        "canonical_sha256"
    ] == canonical_json_sha256(setup.contract)

    ledger_ids = [entry["ledger_id"] for entry in read_model["failure_ledger"]]
    assert "ledger_long_context_capture_one_shot_consumed" in ledger_ids
    assert (
        "ledger_long_context_early_visits_near_degenerate" in ledger_ids
    )
    ledger_by_id = {
        entry["ledger_id"]: entry for entry in read_model["failure_ledger"]
    }
    consumed_entry = ledger_by_id[
        "ledger_long_context_capture_one_shot_consumed"
    ]
    assert consumed_entry["kind"] == "AUTHORITY_BLOCK"
    assert consumed_entry["severity"] == "CRITICAL"
    assert consumed_entry["gate_outcome"] == "BLOCKED"
    assert consumed_entry["blocking"] is True
    assert consumed_entry["source_binding_id"] == (
        atlas.LONG_CONTEXT_TAP_PACKAGE_BINDING_ID
    )
    assert atlas.LONG_CONTEXT_TAP_PACKAGE_ID in consumed_entry["detail"]
    near_degenerate_entry = ledger_by_id[
        "ledger_long_context_early_visits_near_degenerate"
    ]
    assert near_degenerate_entry["kind"] == "MISSING_EVIDENCE"
    assert near_degenerate_entry["severity"] == "HIGH"
    assert near_degenerate_entry["gate_outcome"] == "NOT_RUN"
    assert near_degenerate_entry["blocking"] is False
    assert near_degenerate_entry["source_binding_id"] == (
        atlas.LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING_ID
    )
    assert "59,233,962.98" in near_degenerate_entry["detail"]
    assert "exact-equality abstention" in near_degenerate_entry["detail"]

    assert "LONG_CONTEXT_CAPTURE_ONE_SHOT_CONSUMED" in read_model[
        "blockers"
    ]
    assert "LONG_CONTEXT_EARLY_VISITS_NEAR_DEGENERATE" in read_model[
        "blockers"
    ]
    assert (
        "The long-context module-tap/routing capture covers 2 prompt "
        "groups (16 prompts) of 1,381–1,383 Inkling tokens; its "
        "statistics are descriptive over those groups only."
    ) in read_model["limitations"]
    assert (
        "At visit 0 the positive group's post-attention/post-MLP "
        "states and visit-1 entry state, and all but one shuffled-"
        "control visit-0 state, are near-degenerate (huge scale "
        "fits); they are not mechanism evidence."
    ) in read_model["limitations"]
    assert (
        "MoE routing aggregates describe only the final token's "
        "top-8-of-128 selection per layer visit and do not identify "
        "expert mechanisms or individual neurons."
    ) in read_model["limitations"]

    state_summary = read_model["state_summary"]
    assert state_summary["blocker_count"] == 12
    assert state_summary["failure_ledger_count"] == 10
    assert state_summary["source_binding_count"] == 91
    assert state_summary["long_context_group_count"] == 2
    assert state_summary["long_context_prompt_count"] == 16
    assert state_summary["long_context_active_token_count"] == 22112
    assert state_summary["long_context_min_prompt_token_count"] == 1381
    assert state_summary["long_context_max_prompt_token_count"] == 1383
    assert (
        state_summary["long_context_all_prompts_exceed_sliding_window"] is True
    )
    assert state_summary["long_context_measured_vector_count"] == 285
    assert state_summary["long_context_abstained_vector_count"] == 5
    assert state_summary["long_context_not_applicable_count"] == 4
    assert state_summary["long_context_routing_observation_count"] == 768
    assert state_summary["long_context_routing_unique_experts_total"] == len(
        routing_union
    )
    assert state_summary[
        "long_context_routing_unique_experts_per_visit_min"
    ] == routing["all_visit_columns"]["unique_expert_count_min"]
    assert state_summary[
        "long_context_routing_unique_experts_per_visit_max"
    ] == routing["all_visit_columns"]["unique_expert_count_max"]
    assert state_summary[
        "long_context_routing_max_expert_selection_share_max"
    ] == routing["all_visit_columns"]["max_expert_selection_share_max"]
    assert state_summary[
        "long_context_routing_mean_top8_weight_entropy_mean"
    ] == routing["all_visit_columns"]["mean_top8_weight_entropy_mean"]
    assert state_summary[
        "long_context_sliding_window_full_coverage_visit_count"
    ] == 38
    assert state_summary[
        "long_context_full_attention_full_coverage_visit_count"
    ] == 8
    assert state_summary[
        "long_context_attention_transition_mean_rmse_sliding_window"
    ] == attention["sliding_window"]["attention_transition_mean_rmse"]
    assert state_summary[
        "long_context_mlp_transition_mean_rmse_sliding_window"
    ] == attention["sliding_window"]["mlp_transition_mean_rmse"]
    assert state_summary[
        "long_context_attention_transition_mean_rmse_full_attention"
    ] == attention["full_attention"]["attention_transition_mean_rmse"]
    assert state_summary[
        "long_context_mlp_transition_mean_rmse_full_attention"
    ] == attention["full_attention"]["mlp_transition_mean_rmse"]
    assert state_summary["live_session_opened"] is False
    assert state_summary["model_load_performed"] is False
    assert state_summary["scientific_claim_ready"] is False
    assert state_summary["atlas_admission_established"] is False


def test_read_model_rejects_prohibited_keys_and_mutations(
    setup: SimpleNamespace,
) -> None:
    base = setup.read_model

    prohibited_top = deepcopy(base)
    prohibited_top["hidden_states"] = []
    result = _validate(prohibited_top, setup)
    assert result["valid"] is False
    assert "prohibited_raw_key:$.hidden_states" in result["errors"]

    prohibited_nested = deepcopy(base)
    prohibited_nested["captured_visit_vectors"][0]["activations"] = []
    result = _validate(prohibited_nested, setup)
    assert result["valid"] is False
    assert (
        "prohibited_raw_key:$.captured_visit_vectors[0].activations"
        in result["errors"]
    )

    prohibited_module_tap = deepcopy(base)
    prohibited_module_tap["module_tap_diagnostics"]["logits"] = []
    result = _validate(prohibited_module_tap, setup)
    assert result["valid"] is False
    assert any(
        error.startswith("prohibited_raw_key:$.module_tap_diagnostics.logits")
        for error in result["errors"]
    )

    prohibited_long_context = deepcopy(base)
    prohibited_long_context["long_context_module_tap_routing"][
        "diagnostics"
    ]["logits"] = []
    result = _validate(prohibited_long_context, setup)
    assert result["valid"] is False
    assert any(
        error.startswith(
            "prohibited_raw_key:$.long_context_module_tap_routing."
            "diagnostics.logits"
        )
        for error in result["errors"]
    )

    mutated_visit = deepcopy(base)
    mutated_visit["visits"][8]["evidence_state"] = "NOT_MEASURED"
    result = _validate(mutated_visit, setup)
    assert result["valid"] is False
    assert "visit_not_measured:8" in result["errors"]
    assert "read_model_section_mismatch:visits" in result["errors"]
    assert "read_model_not_exact_regeneration" in result["errors"]

    mutated_layer = deepcopy(base)
    mutated_layer["layers"][0]["measured_visit_indices"] = []
    result = _validate(mutated_layer, setup)
    assert result["valid"] is False
    assert "layer_measured_visits_incomplete:0" in result["errors"]
    assert "read_model_section_mismatch:layers" in result["errors"]
    assert "read_model_not_exact_regeneration" in result["errors"]

    mutated_module_tap = deepcopy(base)
    mutated_module_tap["module_tap_package"]["measured_vector_count"] = 1
    result = _validate(mutated_module_tap, setup)
    assert result["valid"] is False
    assert (
        "module_tap_package_field_mismatch:measured_vector_count"
        in result["errors"]
    )
    assert "read_model_section_mismatch:module_tap_package" in result["errors"]
    assert "read_model_not_exact_regeneration" in result["errors"]

    mutated_long_context_package = deepcopy(base)
    mutated_long_context_package["long_context_module_tap_routing"][
        "package"
    ]["measured_vector_count"] = 1
    result = _validate(mutated_long_context_package, setup)
    assert result["valid"] is False
    assert (
        "long_context_module_tap_package_field_mismatch:measured_vector_count"
        in result["errors"]
    )
    assert (
        "read_model_section_mismatch:long_context_module_tap_routing"
        in result["errors"]
    )
    assert "read_model_not_exact_regeneration" in result["errors"]

    mutated_long_context_diagnostics = deepcopy(base)
    mutated_long_context_diagnostics["long_context_module_tap_routing"][
        "diagnostics"
    ]["counts"]["measured_vector_count"] = 1
    result = _validate(mutated_long_context_diagnostics, setup)
    assert result["valid"] is False
    assert (
        "long_context_module_tap_diagnostics_invalid" in result["errors"]
    )
    assert (
        "read_model_section_mismatch:long_context_module_tap_routing"
        in result["errors"]
    )
    assert "read_model_not_exact_regeneration" in result["errors"]

    mutated_long_context_claim = deepcopy(base)
    mutated_long_context_claim["long_context_module_tap_routing"][
        "diagnostics"
    ]["claim_upgrade"] = True
    result = _validate(mutated_long_context_claim, setup)
    assert result["valid"] is False
    assert any(
        error.startswith(
            "long_context_module_tap_diagnostics_error:"
        )
        for error in result["errors"]
    ) or "long_context_module_tap_diagnostics_contract_mismatch" in result[
        "errors"
    ]

    mutated_long_context_binding = deepcopy(base)
    for binding in mutated_long_context_binding["source_bindings"]:
        if binding["source_binding_id"] == (
            atlas.LONG_CONTEXT_TAP_PACKAGE_BINDING_ID
        ):
            binding["canonical_sha256"] = "0" * 64
    result = _validate(mutated_long_context_binding, setup)
    assert result["valid"] is False
    assert (
        "binding_digest_mismatch:binding_long_context_module_tap_package"
        in result["errors"]
    )

    mutated_long_context_artifact = deepcopy(base)
    for artifact in mutated_long_context_artifact["source_artifacts"]:
        if artifact["artifact_id"] == (
            "inkling2_long_context_module_tap_vectors"
        ):
            artifact["canonical_sha256"] = "0" * 64
    result = _validate(mutated_long_context_artifact, setup)
    assert result["valid"] is False
    assert (
        "binding_digest_mismatch:"
        "binding_long_context_module_tap_diagnostics" in result["errors"]
    )

    mutated_contract_ref = deepcopy(base)
    mutated_contract_ref["contract_ref"]["canonical_sha256"] = "0" * 64
    result = _validate(mutated_contract_ref, setup)
    assert result["valid"] is False
    assert "contract_ref_digest_mismatch" in result["errors"]

    mutated_authority = deepcopy(base)
    mutated_authority["authority_state"] = "EXECUTE"
    result = _validate(mutated_authority, setup)
    assert result["valid"] is False
    assert "invalid_read_model_field:authority_state" in result["errors"]

    mutated_state_summary = deepcopy(base)
    mutated_state_summary["state_summary"][
        "long_context_measured_vector_count"
    ] = 1
    result = _validate(mutated_state_summary, setup)
    assert result["valid"] is False
    assert "read_model_section_mismatch:state_summary" in result["errors"]


def test_builder_fails_closed_on_invalid_inputs(
    setup: SimpleNamespace,
) -> None:
    base_kwargs = {
        "catalog": setup.catalog,
        "aggregate_package": setup.aggregate,
        "capture_package": setup.capture_package,
        "module_tap_package": setup.module_tap_package,
        "long_context_module_tap_package": setup.long_context_package,
        "contract": setup.contract,
        "created_at": "2026-12-27T00:00:00Z",
    }
    with pytest.raises(ValueError, match="created_at"):
        build_inkling2_model_atlas_v4_read_model(
            **{**base_kwargs, "created_at": ""}
        )
    with pytest.raises(ValueError, match="contract"):
        build_inkling2_model_atlas_v4_read_model(
            **{**base_kwargs, "contract": {"contract_id": "tampered"}}
        )
    with pytest.raises(ValueError, match="aggregate"):
        build_inkling2_model_atlas_v4_read_model(
            **{**base_kwargs, "aggregate_package": {"valid": False}}
        )
    with pytest.raises(ValueError, match="capture"):
        build_inkling2_model_atlas_v4_read_model(
            **{**base_kwargs, "capture_package": {"valid": False}}
        )
    with pytest.raises(ValueError, match="module-tap"):
        build_inkling2_model_atlas_v4_read_model(
            **{**base_kwargs, "module_tap_package": {"valid": False}}
        )
    with pytest.raises(ValueError, match="long-context"):
        build_inkling2_model_atlas_v4_read_model(
            **{
                **base_kwargs,
                "long_context_module_tap_package": {"valid": False},
            }
        )

    drifted_long_context = deepcopy(setup.long_context_package)
    drifted_long_context["payloads"]["summary"][
        "measured_vector_count"
    ] = 0
    with pytest.raises(ValueError, match="long-context"):
        build_inkling2_model_atlas_v4_read_model(
            **{
                **base_kwargs,
                "long_context_module_tap_package": drifted_long_context,
            }
        )

    drifted_file_binding = deepcopy(setup.long_context_package)
    drifted_file_binding["files"]["manifest"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="file binding"):
        build_inkling2_model_atlas_v4_read_model(
            **{
                **base_kwargs,
                "long_context_module_tap_package": drifted_file_binding,
            }
        )

    drifted_module_tap = deepcopy(setup.module_tap_package)
    drifted_module_tap["payloads"]["summary"]["measured_vector_count"] = 0
    with pytest.raises(ValueError, match="module-tap"):
        build_inkling2_model_atlas_v4_read_model(
            **{
                **base_kwargs,
                "module_tap_package": drifted_module_tap,
            }
        )


# ---------------------------------------------------------------------------
# HTML renderer and validator
# ---------------------------------------------------------------------------


def test_html_contains_required_text_and_tables(
    setup: SimpleNamespace,
) -> None:
    read_model = setup.read_model
    content = render_inkling2_model_atlas_v4_html(read_model)
    validation = _validate_html(content, read_model, setup)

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

    assert content == render_inkling2_model_atlas_v4_html(read_model)
    assert content.count('class="visit-cell') == 49
    assert content.count('class="visit-cell inspectable visit-measured"') == 48
    assert content.count('class="visit-cell inspectable visit-abstained"') == 1
    assert content.count('class="visit-cell inspectable visit-unmeasured"') == 0
    assert content.count('<tr class="visit-row"') == 49
    assert content.count('<tr class="layer-row') == 24
    assert content.count('<tr class="loop-transition-row"') == 12
    assert content.count('<tr class="vector-row">') == 49 * 26
    assert content.count('<tr class="g5-cell-row"') == 9
    assert content.count('<tr class="ledger-row"') == 10
    assert content.count('<tr class="module-tap-subblock-row"') == 48
    assert content.count('<tr class="module-tap-loop-row"') == 108
    assert content.count('<tr class="long-context-subblock-row"') == 48
    assert content.count('<tr class="long-context-routing-row"') == 48
    assert content.count("Table equivalent") >= 9
    assert "Neural Atlas · Inkling-2-Mini Model Atlas v4" in content
    assert 'id="module-taps"' in content
    assert 'href="#module-taps"' in content
    assert 'id="long-context-module-taps"' in content
    assert 'href="#long-context-module-taps"' in content
    assert "Long-context module taps and MoE routing" in content
    assert 'id="long-context-tap-identity-table"' in content
    assert 'id="long-context-length-summary-table"' in content
    assert 'id="long-context-length-table"' in content
    assert 'id="long-context-cross-tap-table"' in content
    assert 'id="long-context-identical-prelude-table"' in content
    assert 'id="long-context-attention-kind-table"' in content
    assert 'id="long-context-subblock-table"' in content
    assert 'id="long-context-routing-table"' in content
    assert (
        "Diagnostic only; no claim upgrade. Not a convergence theorem. "
        "Sliding window (1024 tokens) is active on this family; early "
        "visit-0/1 cells can be near-degenerate (huge scale fits)."
    ) in content
    assert "Near-degenerate" in content
    assert "Sliding window" in content
    assert "sliding_window" in content
    assert "full_attention" in content
    assert "MoE routing" in content
    assert "1,381-1,383 Inkling tokens" in content
    assert "24 explicit abstentions" in content
    assert "52 not-applicable final-readout cells" in content
    assert (
        "49 / 49 VISIT STATES CAPTURED · 48 MEASURED · 1 ABSTAINED · "
        "0 NOT MEASURED"
    ) in content
    assert "Explicit abstention" in content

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
    content = render_inkling2_model_atlas_v4_html(read_model)

    mutated_text = content.replace(
        "No research recomputation", "Research recomputation enabled"
    )
    validation = _validate_html(mutated_text, read_model, setup)
    assert validation["valid"] is False
    assert "html_not_exact_regeneration" in validation["errors"]
    assert (
        "required_html_text_missing:No research recomputation"
        in validation["errors"]
    )

    mutated_required = content.replace(
        "Long-context module taps", "Long context taps"
    )
    validation = _validate_html(mutated_required, read_model, setup)
    assert validation["valid"] is False
    assert (
        "required_html_text_missing:Long-context module taps"
        in validation["errors"]
    )

    mutated_caveat = content.replace(
        "Diagnostic only; no claim upgrade.", "Claim upgrade enabled."
    )
    validation = _validate_html(mutated_caveat, read_model, setup)
    assert validation["valid"] is False
    assert "html_not_exact_regeneration" in validation["errors"]

    mutated_prohibited = content.replace(
        "View only", "View only https://example.invalid"
    )
    validation = _validate_html(mutated_prohibited, read_model, setup)
    assert validation["valid"] is False
    assert "prohibited_html_substring:https://" in validation["errors"]

    mutated_key = content.replace("View only", 'View only "hidden_states"')
    validation = _validate_html(mutated_key, read_model, setup)
    assert validation["valid"] is False
    assert "prohibited_raw_key_rendered:hidden_states" in validation["errors"]

    mutated_model = deepcopy(read_model)
    mutated_model["authority_state"] = "EXECUTE"
    validation = _validate_html(content, mutated_model, setup)
    assert validation["valid"] is False
    assert "read_model_invalid" in validation["errors"]

    mutated_long_context = deepcopy(read_model)
    mutated_long_context["long_context_module_tap_routing"][
        "diagnostics"
    ]["claim_upgrade"] = True
    validation = _validate_html(content, mutated_long_context, setup)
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
    assert manifest_first["package_id"] == PACKAGE_ID
    assert manifest_first["package_id"] == (
        "neural_atlas_inkling2_model_atlas_v4_package"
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

    loaded = load_inkling2_model_atlas_v4_package(
        repo_root=REPO_ROOT,
        package_dir=first,
        catalog=setup.catalog,
        aggregate_package=setup.aggregate,
        capture_package=setup.capture_package,
        module_tap_package=setup.module_tap_package,
        long_context_module_tap_package=setup.long_context_package,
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
    model_validation = validation_receipt["read_model_validation"]
    assert model_validation["valid"] is True
    assert model_validation["module_tap_measured_vector_count"] == 3746
    assert model_validation["module_tap_abstained_vector_count"] == 24
    assert model_validation["long_context_prompt_count"] == 16
    assert model_validation["long_context_measured_vector_count"] == 285
    assert model_validation["long_context_abstained_vector_count"] == 5
    assert model_validation["long_context_routing_observation_count"] == 768
    assert model_validation["long_context_sliding_window_active"] is True
    assert model_validation["long_context_unique_experts_total"] > 0
    assert model_validation["subblock_visit_count"] == 48
    assert model_validation["loop_pass_layer_count"] == 12
    assert model_validation["cross_tap_identity_identical"] is True
    assert model_validation["source_binding_count"] == 91
    assert validation_receipt["html_validation"]["valid"] is True


def test_package_writer_refuses_repo_and_nonempty(
    setup: SimpleNamespace, tmp_path: Path
) -> None:
    repo_internal = REPO_ROOT / "generated-inkling2-model-atlas-v4-test"
    with pytest.raises(RuntimeError, match="inside repo"):
        write_inkling2_model_atlas_v4_package(
            repo_root=REPO_ROOT,
            output_dir=repo_internal,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            capture_package=setup.capture_package,
            module_tap_package=setup.module_tap_package,
            long_context_module_tap_package=setup.long_context_package,
            contract=setup.contract,
            created_at="2026-12-27T00:00:00Z",
        )
    assert not repo_internal.exists()

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "existing.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="absent or empty"):
        write_inkling2_model_atlas_v4_package(
            repo_root=REPO_ROOT,
            output_dir=nonempty,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            capture_package=setup.capture_package,
            module_tap_package=setup.module_tap_package,
            long_context_module_tap_package=setup.long_context_package,
            contract=setup.contract,
            created_at="2026-12-27T00:00:00Z",
        )


def test_loader_rejects_extra_file_symlink_digest_tamper_and_stale_receipt(
    setup: SimpleNamespace, tmp_path: Path
) -> None:
    def load(package_dir: Path) -> dict[str, object]:
        return load_inkling2_model_atlas_v4_package(
            repo_root=REPO_ROOT,
            package_dir=package_dir,
            catalog=setup.catalog,
            aggregate_package=setup.aggregate,
            capture_package=setup.capture_package,
            module_tap_package=setup.module_tap_package,
            long_context_module_tap_package=setup.long_context_package,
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

    schema_dir = tmp_path / "schema"
    _write_valid_package(setup, schema_dir)
    manifest_path = schema_dir / "manifest.json"
    manifest = load_json_object(manifest_path)
    manifest["schema_version"] = "tampered"
    _write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="manifest schema mismatch"):
        load(schema_dir)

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

    model_tamper_dir = tmp_path / "model-tamper"
    _write_valid_package(setup, model_tamper_dir)
    model_path = model_tamper_dir / READ_MODEL_FILE_NAME
    model = load_json_object(model_path)
    model["long_context_module_tap_routing"]["package"][
        "measured_vector_count"
    ] = 1
    _write_json(model_path, model)
    manifest_path = model_tamper_dir / "manifest.json"
    manifest = load_json_object(manifest_path)
    for entry in manifest["files"]:
        if entry["path"] == READ_MODEL_FILE_NAME:
            entry["sha256"] = _file_sha256(model_path)
    _write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="read model invalid"):
        load(model_tamper_dir)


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
            "--module-tap-package-dir",
            str(setup.module_tap_dir),
            "--long-context-tap-package-dir",
            str(setup.long_context_dir),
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
            "--module-tap-package-dir",
            str(setup.module_tap_dir),
            "--long-context-tap-package-dir",
            str(setup.long_context_dir),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert set(report) == {
        "schema_version",
        "valid",
        "errors",
        "read_model_id",
        "layer_count",
        "visit_state_count",
        "captured_visit_count",
        "not_measured_visit_count",
        "g5_cell_count",
        "module_tap_measured_vector_count",
        "module_tap_abstained_vector_count",
        "long_context_prompt_count",
        "long_context_measured_vector_count",
        "long_context_abstained_vector_count",
        "long_context_routing_observation_count",
        "long_context_sliding_window_active",
        "long_context_unique_experts_total",
        "subblock_visit_count",
        "loop_pass_layer_count",
        "cross_tap_identity_identical",
        "source_binding_count",
        "authority_state",
        "scientific_claim_ready",
    }
    assert report["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert report["valid"] is True
    assert report["errors"] == []
    assert report["read_model_id"] == READ_MODEL_ID
    assert report["layer_count"] == 24
    assert report["visit_state_count"] == 49
    assert report["captured_visit_count"] == 49
    assert report["not_measured_visit_count"] == 0
    assert report["g5_cell_count"] == 9
    assert report["module_tap_measured_vector_count"] == 3746
    assert report["module_tap_abstained_vector_count"] == 24
    assert report["long_context_prompt_count"] == 16
    assert report["long_context_measured_vector_count"] == 285
    assert report["long_context_abstained_vector_count"] == 5
    assert report["long_context_routing_observation_count"] == 768
    assert report["long_context_sliding_window_active"] is True
    assert report["long_context_unique_experts_total"] > 0
    assert report["subblock_visit_count"] == 48
    assert report["loop_pass_layer_count"] == 12
    assert report["cross_tap_identity_identical"] is True
    assert report["source_binding_count"] == 91
    assert report["authority_state"] == "VIEW_ONLY"
    assert report["scientific_claim_ready"] is False


def test_cli_constants_match_frozen_catalog_and_contract() -> None:
    catalog = build_inkling2_model_catalog()
    validation = validate_inkling2_model_catalog(catalog)
    assert validation["valid"] is True
    assert validation["canonical_sha256"] == CATALOG_CANONICAL_SHA256
    assert CONTRACT_ID == "neural_atlas_inkling2_model_atlas_v4"
    assert CONTRACT_SCHEMA_VERSION == (
        "sno.neural_atlas_inkling2_model_atlas_contract.v4"
    )
    assert READ_MODEL_SCHEMA_VERSION == (
        "sno.neural_atlas_inkling2_model_atlas.v4"
    )
    assert READ_MODEL_EVIDENCE_CLASS == (
        "NEURAL_ATLAS_METADATA_ONLY_INKLING2_MODEL_ATLAS"
    )
    assert READ_MODEL_CLAIM_CLASSIFICATION == (
        "inkling2_model_atlas_not_measurement_model_or_scientific_evidence"
    )


def test_folio_export_accepts_v4_read_model(
    setup: SimpleNamespace,
) -> None:
    from neural_geometry.neural_atlas_folio_export import (
        FOLIO_INPUT_SCHEMA_VERSION,
        convert_inkling2_v2_read_model_to_folio_input,
    )

    exported = convert_inkling2_v2_read_model_to_folio_input(setup.read_model)
    assert exported["schema_version"] == FOLIO_INPUT_SCHEMA_VERSION
    assert exported["atlas_id"] == "inkling2-mini-oq4e-mtp-v4-folio-spine"
    assert exported["source_read_model_ref"]["schema_version"] == (
        READ_MODEL_SCHEMA_VERSION
    )
    assert exported["authority_state"] == "NO_AUTHORITY"
    assert exported["execution_authorized"] is False
    assert exported["raw_payloads_included"] is False
    assert len(exported["anchors"]) == 26
    assert len(exported["visits"]) == 49


# ---------------------------------------------------------------------------
# Real outside-Git packages (read-only, skipped when unavailable).
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not all(
        path.is_dir()
        for path in (
            REAL_AGGREGATE_PACKAGE_DIR,
            REAL_CAPTURE_PACKAGE_DIR,
            REAL_MODULE_TAP_PACKAGE_DIR,
            REAL_LONG_CONTEXT_TAP_PACKAGE_DIR,
        )
    ),
    reason="outside-Git Inkling2 lab packages are not present",
)
def test_real_outside_git_packages_build_in_memory(
    tmp_path: Path,
) -> None:
    catalog = build_inkling2_model_catalog()
    contract = load_json_object(REPO_ROOT / CONTRACT_PATH)
    aggregate = v2._load_aggregate_package(
        REAL_AGGREGATE_PACKAGE_DIR, repo_root=REPO_ROOT
    )
    capture_package = v2.load_inkling2_capture_package(
        package_dir=REAL_CAPTURE_PACKAGE_DIR, repo_root=REPO_ROOT
    )
    module_tap_package = module_tap.load_inkling2_module_tap_package(
        package_dir=REAL_MODULE_TAP_PACKAGE_DIR, repo_root=REPO_ROOT
    )
    long_context_package = (
        module_tap_v2.load_inkling2_module_tap_package_v2(
            REAL_LONG_CONTEXT_TAP_PACKAGE_DIR, repo_root=REPO_ROOT
        )
    )
    read_model = build_inkling2_model_atlas_v4_read_model(
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_package,
        contract=contract,
        created_at="2026-12-27T00:00:00Z",
    )
    validation = validate_inkling2_model_atlas_v4_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_package,
    )
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["layer_count"] == 24
    assert validation["visit_state_count"] == 49
    assert validation["captured_visit_count"] == 49
    assert validation["not_measured_visit_count"] == 0
    assert validation["g5_cell_count"] == 9
    assert validation["module_tap_measured_vector_count"] == 3746
    assert validation["module_tap_abstained_vector_count"] == 24
    assert validation["long_context_prompt_count"] == 16
    assert validation["long_context_measured_vector_count"] == 285
    assert validation["long_context_abstained_vector_count"] == 5
    assert validation["long_context_routing_observation_count"] == 768
    assert validation["long_context_sliding_window_active"] is True
    assert validation["long_context_unique_experts_total"] == 119
    assert validation["subblock_visit_count"] == 48
    assert validation["loop_pass_layer_count"] == 12
    assert validation["cross_tap_identity_identical"] is True
    assert validation["source_binding_count"] == 91
    assert validation["authority_state"] == "VIEW_ONLY"
    assert validation["scientific_claim_ready"] is False

    assert set(read_model) == EXPECTED_TOP_LEVEL_KEYS
    assert len(read_model["lineage_nodes"]) == 12
    assert len(read_model["lineage_edges"]) == 12
    assert len(read_model["source_artifacts"]) == 18
    assert len(read_model["source_bindings"]) == 91
    assert len(read_model["failure_ledger"]) == 10
    assert len(read_model["blockers"]) == 12
    assert len(read_model["limitations"]) == 15

    long_context = read_model["long_context_module_tap_routing"]
    package = long_context["package"]
    assert package["package_id"] == (
        "inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530"
    )
    assert package["one_shot_run_id"] == (
        "pythia410m-inkling2-mini-module-tap-capture-20261227-v2"
    )
    assert package["protocol_id"] == (
        "neural_geometry_inkling2_module_tap_capture_protocol_v2"
    )
    assert package["protocol_canonical_sha256"] == (
        "6a5d5898097a08be8188ebdff6f9b8de1df1a9da84912ba71ec4debb7285333b"
    )
    assert package["protocol_file_sha256"] == (
        "597fb21ced5c4f954e5f90f89527fbcc0d4ec9aa179282bd46ebe7a9dd973030"
    )
    assert package["prompt_family_id"] == (
        "inkling2_long_context_compass_cycle_v1"
    )
    assert package["prompt_count"] == 16
    assert package["group_count"] == 2
    assert package["visit_state_count"] == 49
    assert package["active_token_count"] == 22112
    assert package["min_prompt_token_count"] == 1381
    assert package["max_prompt_token_count"] == 1383
    assert package["sliding_window_size"] == 1024
    assert package["all_prompts_exceed_sliding_window"] is True
    assert package["tap_ids"] == [
        "visit_entry",
        "post_attention",
        "post_mlp",
        "moe_routing",
    ]
    assert package["tap_visit_count_per_group"] == 193
    assert package["measured_vector_count"] == 285
    assert package["abstained_vector_count"] == 5
    assert package["not_applicable_count"] == 4
    assert package["vector_status_counts"] == {
        "MEASURED_VECTOR": 285,
        "ABSTAIN_IDENTICAL_UNIT_STATES": 5,
        "NOT_APPLICABLE_FINAL_READOUT": 4,
    }
    assert package["routing_observation_count"] == 768
    assert package["authorization_consumed"] is True
    assert package["retry_under_same_protocol_authorized"] is False
    assert package["replication_opened"] is False
    assert package["evidence_stage"] == "E1"
    assert package["claim_classification"] == (
        "long_context_module_tap_and_routing_capture_metadata_only_no_scientific_claim"
    )

    diagnostics = long_context["diagnostics"]
    assert diagnostics["schema_version"] == (
        "sno.inkling2_module_tap_diagnostics.v2"
    )
    assert diagnostics["diagnostic_only"] is True
    assert diagnostics["claim_upgrade"] is False
    assert diagnostics["gate_effect"] == "none"
    assert diagnostics["source_package_id"] == package["package_id"]
    assert diagnostics["source_one_shot_run_id"] == package["one_shot_run_id"]
    assert diagnostics["source_binding_id"] == (
        "binding_module_tap_diagnostics_v2"
    )
    assert diagnostics["counts"]["measured_vector_count"] == 285
    assert diagnostics["counts"]["abstained_vector_count"] == 5
    assert diagnostics["counts"]["not_applicable_count"] == 4
    assert diagnostics["counts"]["routing_observation_count"] == 768
    assert diagnostics["counts"]["subblock_visit_count"] == 48
    assert diagnostics["counts"]["subblock_transition_count"] == 144
    assert diagnostics["counts"]["loop_pass_layer_count"] == 12
    assert diagnostics["counts"]["cross_tap_identity_identical"] is True
    assert diagnostics["counts"]["sliding_window_active"] is True
    assert diagnostics["counts"]["identical_prelude_identical_by_tap"] == {
        "visit_entry": True,
        "post_attention": False,
        "post_mlp": False,
    }

    context = diagnostics["context_length_summary"]
    assert context == {
        "sliding_window_size": 1024,
        "prompt_count": 16,
        "min_prompt_token_count": 1381,
        "max_prompt_token_count": 1383,
        "total_active_token_count": 22112,
        "sliding_window_exceeded_prompt_count": 16,
        "all_prompts_exceed_sliding_window": True,
        "per_group": context["per_group"],
    }
    assert len(context["per_group"]) == 2

    prelude = diagnostics["identical_prelude_check"]
    assert prelude["visit_entry"]["identical"] is True
    assert prelude["visit_entry"]["max_absolute_difference"] == 0.0
    assert prelude["post_attention"]["identical"] is False
    assert prelude["post_mlp"]["identical"] is False

    cross_tap = diagnostics["cross_tap_identity_check"]
    assert cross_tap["identical"] is True
    assert cross_tap["max_absolute_difference"] == 0.0
    assert cross_tap["compared_visit_count"] == 45
    assert cross_tap["excluded_visit_indices"] == [17, 29, 47]
    assert len(cross_tap["per_visit"]) == 45
    assert all(item["identical"] is True for item in cross_tap["per_visit"])

    attention = {
        entry["attention_kind"]: entry
        for entry in diagnostics["attention_kind_summary"]
    }
    assert attention["sliding_window"]["visit_count"] == 40
    assert attention["sliding_window"]["full_coverage_visit_count"] == 38
    assert attention["sliding_window"]["partial_coverage_visit_indices"] == [
        0,
        1,
    ]
    assert attention["sliding_window"]["attention_transition_mean_rmse"] == (
        0.05315687009958298
    )
    assert attention["sliding_window"]["mlp_transition_mean_rmse"] == (
        0.07654280423790956
    )
    assert attention["full_attention"]["visit_count"] == 8
    assert attention["full_attention"]["full_coverage_visit_count"] == 8
    assert attention["full_attention"]["partial_coverage_visit_indices"] == []
    assert attention["full_attention"]["attention_transition_mean_rmse"] == (
        0.10834069073173043
    )
    assert attention["full_attention"]["mlp_transition_mean_rmse"] == (
        0.049617532503469924
    )

    assert len(diagnostics["subblock_transitions"]) == 48
    assert len(diagnostics["loop_pass_transitions"]) == 12
    assert diagnostics["loop_pass_transitions"][0]["layer_index"] == 6
    assert diagnostics["loop_pass_transitions"][-1]["layer_index"] == 17

    routing = diagnostics["routing_summary"]
    assert routing["top_k"] == 8
    assert routing["num_experts"] == 128
    assert routing["group_count"] == 2
    assert routing["visit_count"] == 48
    assert routing["diagnostic_only"] is True
    assert routing["claim_upgrade"] is False
    assert routing["gate_effect"] == "none"
    assert routing["all_visit_columns"] == {
        "unique_expert_count_min": 8,
        "unique_expert_count_max": 15,
        "mean_top8_weight_entropy_mean": 2.000751658581798,
        "max_expert_selection_share_max": 1.0,
    }
    assert len(routing["per_visit"]) == 48
    routing_union: set[int] = set()
    for entry in routing["per_visit"]:
        assert entry["prompt_observation_count"] == 16
        assert len(entry["selection_counts"]) == 128
        assert sum(entry["selection_counts"]) == 16 * 8
        assert entry["unique_expert_count"] == sum(
            1 for count in entry["selection_counts"] if count > 0
        )
        assert 8 <= entry["unique_expert_count"] <= 15
        assert entry["max_expert_selection_share"] <= 1.0
        for index, count in enumerate(entry["selection_counts"]):
            if count > 0:
                routing_union.add(index)
    assert len(routing_union) == 119

    state_summary = read_model["state_summary"]
    assert state_summary["long_context_group_count"] == 2
    assert state_summary["long_context_prompt_count"] == 16
    assert state_summary["long_context_active_token_count"] == 22112
    assert state_summary["long_context_min_prompt_token_count"] == 1381
    assert state_summary["long_context_max_prompt_token_count"] == 1383
    assert state_summary[
        "long_context_all_prompts_exceed_sliding_window"
    ] is True
    assert state_summary["long_context_measured_vector_count"] == 285
    assert state_summary["long_context_abstained_vector_count"] == 5
    assert state_summary["long_context_not_applicable_count"] == 4
    assert state_summary["long_context_routing_observation_count"] == 768
    assert state_summary["long_context_routing_unique_experts_total"] == 119
    assert state_summary[
        "long_context_routing_unique_experts_per_visit_min"
    ] == 8
    assert state_summary[
        "long_context_routing_unique_experts_per_visit_max"
    ] == 15
    assert state_summary[
        "long_context_routing_max_expert_selection_share_max"
    ] == 1.0
    assert state_summary[
        "long_context_routing_mean_top8_weight_entropy_mean"
    ] == 2.000751658581798
    assert state_summary[
        "long_context_sliding_window_full_coverage_visit_count"
    ] == 38
    assert state_summary[
        "long_context_full_attention_full_coverage_visit_count"
    ] == 8
    assert state_summary[
        "long_context_attention_transition_mean_rmse_sliding_window"
    ] == 0.05315687009958298
    assert state_summary[
        "long_context_mlp_transition_mean_rmse_sliding_window"
    ] == 0.07654280423790956
    assert state_summary[
        "long_context_attention_transition_mean_rmse_full_attention"
    ] == 0.10834069073173043
    assert state_summary[
        "long_context_mlp_transition_mean_rmse_full_attention"
    ] == 0.049617532503469924

    content = render_inkling2_model_atlas_v4_html(read_model)
    html_validation = validate_inkling2_model_atlas_v4_html(
        content,
        read_model=read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_package,
    )
    assert html_validation["valid"] is True
    assert html_validation["errors"] == []
    assert content.count('<tr class="long-context-subblock-row"') == 48
    assert content.count('<tr class="long-context-routing-row"') == 48

    output_dir = tmp_path / "real_v4_package"
    manifest = write_inkling2_model_atlas_v4_package(
        repo_root=REPO_ROOT,
        output_dir=output_dir,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_package,
        contract=contract,
        created_at="2026-12-27T00:00:00Z",
    )
    assert manifest["package_id"] == PACKAGE_ID
    assert {path.name for path in output_dir.iterdir()} == set(
        PACKAGE_FILE_SET
    )
    loaded = load_inkling2_model_atlas_v4_package(
        repo_root=REPO_ROOT,
        package_dir=output_dir,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_package,
        contract=contract,
    )
    assert loaded == read_model
