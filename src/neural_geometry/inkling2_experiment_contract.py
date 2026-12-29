"""Fail-closed validator for the Inkling-2-Mini experiment-set contract.

The contract freezes the model identity, runtime, observer frame, visit grid,
formal-v1 metric basis, G4 v0.4 prompt roster binding, and analysis gates for
adapting the G4/G5 experiment set to ``Inkling-2-Mini-oQ4e-mtp`` on the M1
Max. It authorizes no model access or execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from neural_geometry import inkling2_observer as observer


CONTRACT_SCHEMA_VERSION = "sno.neural_geometry_inkling2_mini_experiment_set.v1"
CONTRACT_ID = "neural_geometry_inkling2_mini_experiment_set_v1"
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_mini_experiment_set_v1.json"
)
CONTRACT_CANONICAL_SHA256 = (
    "9ecfbbdb6a01890293147512cc2090812b8e3d6c4ba97499a141889bb0c16e0f"
)
CONTRACT_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_mini_experiment_set_validation.v1"
)
CONTRACT_STATUS = "CONTRACT_READY_EXECUTION_NOT_AUTHORIZED"
CONTRACT_EVIDENCE_CLASS = "PAYLOAD_FREE_PREEXECUTION_CROSS_MODEL_OBSERVER_CONTRACT"
CONTRACT_CLAIM_CLASSIFICATION = (
    "preexecution_contract_not_model_measurement_or_scientific_evidence"
)
G4_RECEIPT_SHA256 = (
    "9c891826bee4dd104ff46d65a729b9eaa913b2905bd5b327a2b0919641aeb328"
)
G4_GROUP_RECORDS_SHA256 = (
    "63befd1b213bcdb0a3fd208692bdab62935bd32245c79a9bc9e748462877636a"
)
G4_OPENED_ASSIGNMENTS_SHA256 = (
    "f58063cb478db552b3ae9fa706c2c9d08343b0df49badc743d936b6ec4a39397"
)
REQUIRED_EXCLUDED_PROMPT_SETS = (
    "compass_octants_fullword_shuffled_labels_v0",
    "compass_octants_fullword_v0",
    "months_line_order_control_v0",
    "weekdays_line_order_control_v0",
    "weekdays_shuffled_labels_v0",
    "weekdays_v0",
)

EXPECTED_CELLS = (
    {
        "cell_id": "fixed-gap-24__visit08-to32",
        "axis_id": "visit_position_fixed_gap_24",
        "source_visit": 8,
        "target_visit": 32,
        "source_token_position": "final_token",
        "target_token_position": "final_token",
        "horizon": 24,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-gap-24__visit12-to36",
        "axis_id": "visit_position_fixed_gap_24",
        "source_visit": 12,
        "target_visit": 36,
        "source_token_position": "final_token",
        "target_token_position": "final_token",
        "horizon": 24,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-gap-24__visit16-to40",
        "axis_id": "visit_position_fixed_gap_24",
        "source_visit": 16,
        "target_visit": 40,
        "source_token_position": "final_token",
        "target_token_position": "final_token",
        "horizon": 24,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-gap-24__visit20-to44",
        "axis_id": "visit_position_fixed_gap_24",
        "source_visit": 20,
        "target_visit": 44,
        "source_token_position": "final_token",
        "target_token_position": "final_token",
        "horizon": 24,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-target-48__visit16-to48",
        "axis_id": "horizon_fixed_target_visit_48",
        "source_visit": 16,
        "target_visit": 48,
        "source_token_position": "final_token",
        "target_token_position": "final_token",
        "horizon": 32,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-target-48__visit20-to48",
        "axis_id": "horizon_fixed_target_visit_48",
        "source_visit": 20,
        "target_visit": 48,
        "source_token_position": "final_token",
        "target_token_position": "final_token",
        "horizon": 28,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-target-48__visit28-to48",
        "axis_id": "horizon_fixed_target_visit_48",
        "source_visit": 28,
        "target_visit": 48,
        "source_token_position": "final_token",
        "target_token_position": "final_token",
        "horizon": 20,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "fixed-target-48__visit32-to48",
        "axis_id": "horizon_fixed_target_visit_48",
        "source_visit": 32,
        "target_visit": 48,
        "source_token_position": "final_token",
        "target_token_position": "final_token",
        "horizon": 16,
        "atlas_scope_expansion_eligible": True,
    },
    {
        "cell_id": "observer-ablation__visit24-penultimate-to48-final",
        "axis_id": "observer_frame_ablation",
        "source_visit": 24,
        "target_visit": 48,
        "source_token_position": "penultimate_token",
        "target_token_position": "final_token",
        "horizon": 24,
        "atlas_scope_expansion_eligible": False,
    },
)

EXPECTED_REQUIRED_CONTROLS = (
    "same_cell_source_persistence",
    "inkling2_training_mean",
    "coupled_family_block_permutation_B1000_seed_73021",
    "flat_feature_ablation",
)
EXPECTED_PENALTY_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
EXPECTED_MANDATORY_REPORTING = (
    "overall_primary_macro_nrmse",
    "structured_primary_subgroup_macro_nrmse",
    "control_primary_subgroup_macro_nrmse",
    "per_group_within_0_50_count",
    "raw_per_metric_rmse",
)
EXPECTED_AUTHORIZATION_KEYS = {
    "execution_authorized",
    "model_cache_access_authorized",
    "model_load_authorized",
    "record_generation_authorized",
    "scientific_claim_authorized",
    "one_shot_authorization_present",
}


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Inkling2 contract requires a mapping for {label}")
    return value


def validate_inkling2_experiment_contract(
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the frozen Inkling-2-Mini experiment-set contract fail-closed."""
    if not isinstance(contract, Mapping):
        raise ValueError("Inkling2 experiment contract must be a JSON object")
    if contract.get("schema_version") != CONTRACT_SCHEMA_VERSION:
        raise ValueError("Inkling2 experiment contract schema_version drifted")
    if contract.get("contract_id") != CONTRACT_ID:
        raise ValueError("Inkling2 experiment contract id drifted")
    if contract.get("evidence_class") != CONTRACT_EVIDENCE_CLASS:
        raise ValueError("Inkling2 experiment contract evidence class drifted")
    if contract.get("claim_classification") != CONTRACT_CLAIM_CLASSIFICATION:
        raise ValueError("Inkling2 experiment contract claim classification drifted")
    if contract.get("status") != CONTRACT_STATUS:
        raise ValueError("Inkling2 experiment contract status drifted")
    if contract.get("scientific_claim_ready") is not False:
        raise ValueError("Inkling2 experiment contract must not be claim ready")
    if canonical_json_sha256(contract) != CONTRACT_CANONICAL_SHA256:
        raise ValueError("Inkling2 experiment contract canonical digest drifted")

    model = _require_mapping(contract.get("model_binding"), "model binding")
    model_checks = {
        "model_id": observer.MODEL_ID,
        "base_model_id": observer.BASE_MODEL_ID,
        "architecture": observer.ARCHITECTURE,
        "model_type": observer.MODEL_TYPE,
        "text_model_type": observer.TEXT_MODEL_TYPE,
        "hidden_size": observer.HIDDEN_SIZE,
        "num_hidden_layers": observer.NUM_HIDDEN_LAYERS,
        "vocab_size": observer.VOCAB_SIZE,
        "unpadded_vocab_size": observer.UNPADDED_VOCAB_SIZE,
        "eos_token_id": observer.EOS_TOKEN_ID,
        "num_attention_heads": observer.NUM_ATTENTION_HEADS,
        "num_key_value_heads": observer.NUM_KEY_VALUE_HEADS,
        "head_dim": observer.HEAD_DIM,
        "sliding_window_size": observer.SLIDING_WINDOW_SIZE,
        "rel_extent": observer.REL_EXTENT,
        "n_layers_per_attn_res_block": observer.LAYERS_PER_ATTN_RES_BLOCK,
        "visit_count": observer.VISIT_COUNT,
        "final_readout_index": observer.FINAL_READOUT_INDEX,
        "model_directory_outside_git": observer.MODEL_DIRECTORY_OUTSIDE_GIT,
    }
    for field, expected in model_checks.items():
        if model.get(field) != expected:
            raise ValueError(f"Inkling2 experiment contract model_binding.{field} drifted")
    if model.get("loop_core") != {
        "core_start": observer.LOOP_CORE_START,
        "core_end": observer.LOOP_CORE_END,
        "num_passes": observer.LOOP_NUM_PASSES,
        "is_varloop": False,
    }:
        raise ValueError("Inkling2 experiment contract loop_core drifted")
    if model.get("duplicate_loop_start_visits") != list(
        observer.DUPLICATE_LOOP_START_VISITS
    ):
        raise ValueError("Inkling2 experiment contract duplicate loop visits drifted")
    if model.get("file_digests") != observer.FROZEN_MODEL_FILES:
        raise ValueError("Inkling2 experiment contract model file digests drifted")

    runtime = _require_mapping(contract.get("runtime_binding"), "runtime binding")
    for field, expected in observer.EXPECTED_RUNTIME.items():
        if runtime.get(field) != expected:
            raise ValueError(f"Inkling2 experiment contract runtime_binding.{field} drifted")
    if runtime.get("omlx_patch_file_sha256") != observer.FROZEN_OMLX_PATCH_SHA256:
        raise ValueError("Inkling2 experiment contract oMLX patch digests drifted")

    frame = _require_mapping(contract.get("observer_frame"), "observer frame")
    if (
        frame.get("frame_id") != observer.OBSERVER_FRAME_ID
        or frame.get("loader") != observer.OBSERVER_LOADER
        or frame.get("forward") != observer.OBSERVER_FORWARD
        or frame.get("visit_capture_semantics") != observer.VISIT_CAPTURE_SEMANTICS
        or frame.get("final_readout_semantics") != observer.FINAL_READOUT_SEMANTICS
        or frame.get("token_position") != "final_token"
        or frame.get("observer_ablation_source_token_position") != "penultimate_token"
        or frame.get("input_modality") != "text_only_no_image_tokens"
        or frame.get("batch_size") != 1
        or frame.get("padding") != "none"
    ):
        raise ValueError("Inkling2 experiment contract observer_frame drifted")

    metrics = _require_mapping(contract.get("formal_v1_metrics"), "formal metrics")
    if metrics.get("metric_names") != list(observer.FORMAL_V1_METRIC_NAMES):
        raise ValueError("Inkling2 experiment contract metric names drifted")
    if metrics.get("local_radius") != observer.FORMAL_V1_LOCAL_RADIUS:
        raise ValueError("Inkling2 experiment contract local_radius drifted")
    if metrics.get("builder") != observer.FORMAL_V1_BUILDER:
        raise ValueError("Inkling2 experiment contract metric builder drifted")

    cells = contract.get("cells")
    if not isinstance(cells, list) or len(cells) != len(EXPECTED_CELLS):
        raise ValueError("Inkling2 experiment contract must freeze exactly nine cells")
    if cells != [dict(cell) for cell in EXPECTED_CELLS]:
        raise ValueError("Inkling2 experiment contract cells drifted")
    for cell in cells:
        if not (0 <= int(cell["source_visit"]) < int(cell["target_visit"]) <= observer.FINAL_READOUT_INDEX):
            raise ValueError("Inkling2 experiment contract cell visits are out of range")

    roster = _require_mapping(contract.get("prompt_roster_binding"), "prompt roster binding")
    if (
        roster.get("g4_receipt_file_sha256") != G4_RECEIPT_SHA256
        or roster.get("g4_group_records_file_sha256") != G4_GROUP_RECORDS_SHA256
        or roster.get("opened_group_count") != 26
        or roster.get("opened_assignments_sha256") != G4_OPENED_ASSIGNMENTS_SHA256
        or roster.get("inherited_role_counts")
        != {"shortcut_training": 14, "shortcut_calibration": 6, "primary_evaluation": 6}
        or roster.get("sealed_replication_group_count") != 4
        or roster.get("sealed_replication_family") != "letters"
        or roster.get("replication_opened") is not False
        or roster.get("permanently_excluded_prompt_sets")
        != list(REQUIRED_EXCLUDED_PROMPT_SETS)
        or roster.get("prompt_text_persisted") is not False
    ):
        raise ValueError("Inkling2 experiment contract prompt roster drifted")

    gates = _require_mapping(contract.get("analysis_gates"), "analysis gates")
    fit = _require_mapping(gates.get("g4_style_map_fit"), "g4 style map fit")
    if (
        fit.get("input_visit") != 24
        or fit.get("target_visit") != 48
        or fit.get("normalizer") != "train_only_median_iqr_scale_floor_1e-6"
        or fit.get("penalty_grid") != list(EXPECTED_PENALTY_GRID)
        or fit.get("calibration_selection")
        != "minimum_calibration_macro_error_then_penalty"
        or fit.get("unpenalized_intercept") is not True
        or fit.get("macro_error_tolerance") != 0.5
        or fit.get("minimum_groups_within_tolerance") != 4
        or fit.get("claim_bearing_group_count") != 6
        or fit.get("structured_primary_group_count") != 3
        or fit.get("control_primary_group_count") != 3
        or fit.get("require_structured_subgroup_beats_all_controls") is not True
        or fit.get("required_controls") != list(EXPECTED_REQUIRED_CONTROLS)
        or fit.get("mandatory_subgroup_reporting") != list(EXPECTED_MANDATORY_REPORTING)
    ):
        raise ValueError("Inkling2 experiment contract G4-style map-fit gate drifted")
    localization = _require_mapping(
        gates.get("g5_style_localization"), "g5 style localization"
    )
    if (
        localization.get("measurement_cell_count") != 9
        or localization.get("fixed_map_refit_permitted") is not False
        or localization.get("fixed_map_reselection_permitted") is not False
        or localization.get("normalizer_refit_permitted") is not False
        or not isinstance(localization.get("pocket_candidate_rule"), str)
        or not localization["pocket_candidate_rule"]
    ):
        raise ValueError("Inkling2 experiment contract G5-style localization gate drifted")

    authorization = _require_mapping(contract.get("authorization"), "authorization")
    if set(authorization) != EXPECTED_AUTHORIZATION_KEYS:
        raise ValueError("Inkling2 experiment contract authorization keys drifted")
    if any(value is not False for value in authorization.values()):
        raise ValueError("Inkling2 experiment contract must keep all authorization flags false")

    claims = contract.get("claims_not_supported")
    if not isinstance(claims, list) or not claims or not all(
        isinstance(claim, str) and claim for claim in claims
    ):
        raise ValueError("Inkling2 experiment contract claims_not_supported is missing")

    return {
        "schema_version": CONTRACT_VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "contract_id": CONTRACT_ID,
        "canonical_sha256": CONTRACT_CANONICAL_SHA256,
        "model_id": observer.MODEL_ID,
        "visit_count": observer.VISIT_COUNT,
        "measurement_cell_count": len(cells),
        "opened_group_count": 26,
        "sealed_replication_group_count": 4,
        "formal_v1_metric_names": list(observer.FORMAL_V1_METRIC_NAMES),
        "execution_authorized": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the payload-free Inkling-2-Mini experiment-set contract "
            "without loading a model or reading model weights."
        )
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=CONTRACT_PATH,
        help="Path to the Inkling-2-Mini experiment-set contract JSON.",
    )
    args = parser.parse_args(argv)
    contract_path = args.contract if args.contract.is_absolute() else Path.cwd() / args.contract
    payload = json.loads(contract_path.read_text(encoding="utf-8"))
    report = validate_inkling2_experiment_contract(payload)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
