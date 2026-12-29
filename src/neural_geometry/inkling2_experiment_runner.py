"""Guarded one-shot G4/G5 experiment runner for Inkling-2-Mini on the M1 Max.

The runner is authorization-first: the explicit
``--authorize-inkling2-experiment-one-shot-v2`` flag is checked before path
resolution, protocol reads, model-directory access, model load, or output
creation. It never persists prompt text, hidden states, or logits; the
outside-Git package holds aggregate formal-v1 metric vectors, the nominal
G4-style map result, and the G5-style localization table.

oMLX/MLX is imported lazily only when the real model loader is used. Tests
inject a fake model loader and text-forward callable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from neural_geometry import inkling2_observer as observer
from neural_geometry.inkling2_experiment_analysis import (
    ACTIVE_PARAMETER_COUNT,
    CLAIM_BEARING_GROUP_COUNT,
    CONTROL_PRIMARY_GROUP_COUNT,
    FLAT_FEATURE_NAMES,
    MACRO_ERROR_TOLERANCE,
    MAX_ABS_CORRELATION,
    MAX_CONDITION_NUMBER,
    MIN_FEATURE_STD,
    MIN_PRIMARY_STRUCTURED_FRACTION,
    MINIMUM_GROUPS_WITHIN_TOLERANCE,
    PENALTY_GRID,
    PERMUTATION_ALPHA,
    PERMUTATION_DRAWS,
    PERMUTATION_SEED,
    QUERY_COUNT,
    REQUIRED_CONTROLS,
    SCALE_FLOOR,
    STRUCTURED_PRIMARY_GROUP_COUNT,
    analyze_inkling_g4,
    canonical_prompt_sequence_sha256,
    canonical_text_sha256,
    compute_flat_features,
    evaluate_inkling_g5_cells,
)
from neural_geometry.inkling2_experiment_contract import (
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_ID,
    CONTRACT_PATH,
    EXPECTED_CELLS,
    validate_inkling2_experiment_contract,
)


PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_mini_execution_protocol_v2.json"
)
PROTOCOL_CANONICAL_SHA256 = (
    "ed52c58e12aedf31c23abb97ca111acf60d41c38ffe20b50a905d36c09b47954"
)
SUPERSEDED_V1_PROTOCOL_PATH = (
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_mini_execution_protocol_v1.json"
)
SUPERSEDED_V1_CANONICAL_SHA256 = (
    "8b5b13bad11384c00a89743797e0a58bfd18a865ccebcf62bb21330d598f8691"
)
SUPERSEDED_V1_FILE_SHA256 = (
    "c864b35baf7f7297e4d1df1f58585ab54d41c2e3ab7ca9a9da36594de42b268a"
)
AUTHORIZATION_FLAG = "--authorize-inkling2-experiment-one-shot-v2"
PACKAGE_ROLES = {
    "plan": "inkling2_plan.json",
    "group_metric_vectors": "inkling2_group_metric_vectors.jsonl",
    "g4_result": "inkling2_g4_result.json",
    "g5_result": "inkling2_g5_result.json",
    "summary": "inkling2_summary.json",
    "manifest": "inkling2_manifest.json",
}
ARTIFACT_ROLES = tuple(role for role in PACKAGE_ROLES if role != "manifest")
PLAN_SCHEMA_VERSION = "sno.inkling2_execution_plan.v1"
GROUP_VECTORS_SCHEMA_VERSION = "sno.inkling2_group_metric_vectors.v1"
SUMMARY_SCHEMA_VERSION = "sno.inkling2_experiment_summary.v1"
MANIFEST_SCHEMA_VERSION = "sno.inkling2_experiment_manifest.v1"
VALIDATION_SCHEMA_VERSION = "sno.inkling2_experiment_package_validation.v1"
PROTOCOL_VALIDATION_SCHEMA_VERSION = (
    "sno.inkling2_execution_protocol_validation.v1"
)
ATTEMPT_SCHEMA_VERSION = "sno.inkling2_one_shot_attempt.v1"
FAILURE_SCHEMA_VERSION = "sno.inkling2_execution_failure.v1"
VISIT_KEYS = ("8", "12", "16", "20", "24", "28", "32", "36", "40", "44", "48")


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_json_atomic_new(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"refuse to overwrite: {path}")
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def assert_outside_repo(path: Path, repo_root: Path) -> None:
    try:
        path.resolve().relative_to(repo_root.resolve())
    except ValueError:
        return
    raise ValueError(f"output must be outside Git repository: {repo_root}")


def load_omlx_model(model_dir: Path) -> tuple[Any, Any]:
    from omlx.patches.inkling2.vlm import load

    return load(str(model_dir))


def _mlx_float32(state: Any) -> Any:
    import mlx.core as mx

    return state.astype(mx.float32)


def _mlx_array(array: np.ndarray) -> Any:
    import mlx.core as mx

    return mx.array(array)


def validate_protocol(
    protocol: Mapping[str, Any], *, repo_root: Path
) -> dict[str, Any]:
    if protocol.get("schema_version") != (
        "sno.neural_geometry_inkling2_mini_execution_protocol.v2"
    ):
        raise ValueError("Inkling2 execution protocol schema_version drifted")
    if protocol.get("protocol_id") != "neural_geometry_inkling2_mini_execution_protocol_v2":
        raise ValueError("Inkling2 execution protocol id drifted")
    supersedes = protocol.get("supersedes_protocol")
    if not isinstance(supersedes, Mapping):
        raise ValueError("Inkling2 execution protocol must bind the superseded v1 protocol")
    if (
        supersedes.get("protocol_id") != "neural_geometry_inkling2_mini_execution_protocol_v1"
        or supersedes.get("path") != SUPERSEDED_V1_PROTOCOL_PATH
        or supersedes.get("canonical_sha256") != SUPERSEDED_V1_CANONICAL_SHA256
        or supersedes.get("file_sha256") != SUPERSEDED_V1_FILE_SHA256
        or supersedes.get("consumed_run_id") != "pythia410m-inkling2-mini-localization-20261226-v1"
        or supersedes.get("consumed_package_id") != "inkling2-experiment-a490c9cb-62cb-4030-b93c-234652f97053"
        or supersedes.get("v1_coupled_null_empirical_p_value_as_executed") != 0.13786213786213786
        or supersedes.get("v1_coupled_null_empirical_p_value_corrected") != 0.001998001998001998
        or supersedes.get("v1_g5_corrected_equals_as_executed") is not True
    ):
        raise ValueError("Inkling2 execution protocol superseded v1 binding drifted")
    if protocol.get("scientific_claim_ready") is not False:
        raise ValueError("Inkling2 execution protocol must not be claim ready")
    if canonical_json_sha256(protocol) != PROTOCOL_CANONICAL_SHA256:
        raise ValueError("Inkling2 execution protocol canonical digest drifted")
    authorization = protocol.get("authorization")
    if not isinstance(authorization, Mapping) or not authorization:
        raise ValueError("Inkling2 execution protocol authorization block is missing")
    if any(value is not False for value in authorization.values()):
        raise ValueError("Inkling2 execution protocol must keep all authorization flags false")

    contract_binding = protocol.get("experiment_set_contract")
    if not isinstance(contract_binding, Mapping):
        raise ValueError("Inkling2 experiment-set contract binding is missing")
    if (
        contract_binding.get("contract_id") != CONTRACT_ID
        or contract_binding.get("path") != str(CONTRACT_PATH)
        or contract_binding.get("file_sha256")
        != sha256_file(repo_root / CONTRACT_PATH)
        or contract_binding.get("canonical_sha256") != CONTRACT_CANONICAL_SHA256
    ):
        raise ValueError("Inkling2 experiment-set contract binding drifted")
    contract = load_json(repo_root / CONTRACT_PATH)
    validate_inkling2_experiment_contract(contract)

    model = protocol.get("model_binding")
    if not isinstance(model, Mapping):
        raise ValueError("Inkling2 execution protocol model binding is missing")
    for field, expected in (
        ("model_id", observer.MODEL_ID),
        ("base_model_id", observer.BASE_MODEL_ID),
        ("architecture", observer.ARCHITECTURE),
        ("model_type", observer.MODEL_TYPE),
        ("text_model_type", observer.TEXT_MODEL_TYPE),
        ("hidden_size", observer.HIDDEN_SIZE),
        ("num_hidden_layers", observer.NUM_HIDDEN_LAYERS),
        ("vocab_size", observer.VOCAB_SIZE),
        ("unpadded_vocab_size", observer.UNPADDED_VOCAB_SIZE),
        ("visit_count", observer.VISIT_COUNT),
        ("final_readout_index", observer.FINAL_READOUT_INDEX),
    ):
        if model.get(field) != expected:
            raise ValueError(f"Inkling2 execution protocol model_binding.{field} drifted")
    if model.get("file_digests") != observer.FROZEN_MODEL_FILES:
        raise ValueError("Inkling2 execution protocol model file digests drifted")
    if model.get("loop_core") != {
        "core_start": observer.LOOP_CORE_START,
        "core_end": observer.LOOP_CORE_END,
        "num_passes": observer.LOOP_NUM_PASSES,
        "is_varloop": False,
    }:
        raise ValueError("Inkling2 execution protocol loop_core drifted")

    visits = protocol.get("visits")
    if not isinstance(visits, Mapping):
        raise ValueError("Inkling2 execution protocol visits block is missing")
    if visits.get("capture_layer_ids") != [8, 12, 16, 20, 24, 28, 32, 36, 40, 44]:
        raise ValueError("Inkling2 execution protocol capture visits drifted")
    if (
        visits.get("final_readout_index") != observer.FINAL_READOUT_INDEX
        or visits.get("observer_ablation_source_visit") != 24
        or visits.get("observer_ablation_source_token_position") != "penultimate_token"
    ):
        raise ValueError("Inkling2 execution protocol readout visits drifted")

    if protocol.get("cells") != [dict(cell) for cell in EXPECTED_CELLS]:
        raise ValueError("Inkling2 execution protocol cells drifted")
    metric_basis = protocol.get("metric_basis")
    if not isinstance(metric_basis, Mapping):
        raise ValueError("Inkling2 execution protocol metric basis is missing")
    if (
        metric_basis.get("metric_names") != list(observer.FORMAL_V1_METRIC_NAMES)
        or metric_basis.get("local_radius") != observer.FORMAL_V1_LOCAL_RADIUS
        or metric_basis.get("builder") != observer.FORMAL_V1_BUILDER
    ):
        raise ValueError("Inkling2 execution protocol metric basis drifted")

    roster = protocol.get("prompt_roster")
    if not isinstance(roster, list) or len(roster) != 26:
        raise ValueError("Inkling2 execution protocol prompt roster drifted")
    role_counts = {"shortcut_training": 0, "shortcut_calibration": 0, "primary_evaluation": 0}
    for row in roster:
        role = str(row.get("role"))
        if role not in role_counts:
            raise ValueError("Inkling2 execution protocol contains an unexpected role")
        role_counts[role] += 1
    if role_counts != {
        "shortcut_training": 14,
        "shortcut_calibration": 6,
        "primary_evaluation": 6,
    }:
        raise ValueError("Inkling2 execution protocol opened role counts drifted")
    roster_summary = protocol.get("prompt_roster_summary")
    if not isinstance(roster_summary, Mapping) or (
        roster_summary.get("opened_group_count") != 26
        or roster_summary.get("replication_opened") is not False
        or roster_summary.get("sealed_replication_group_count") != 4
    ):
        raise ValueError("Inkling2 execution protocol roster summary drifted")

    gates = protocol.get("analysis_gates")
    if not isinstance(gates, Mapping):
        raise ValueError("Inkling2 execution protocol analysis gates are missing")
    expected_gates = {
        "penalty_grid": list(PENALTY_GRID),
        "macro_error_tolerance": MACRO_ERROR_TOLERANCE,
        "minimum_groups_within_tolerance": MINIMUM_GROUPS_WITHIN_TOLERANCE,
        "claim_bearing_group_count": CLAIM_BEARING_GROUP_COUNT,
        "structured_primary_group_count": STRUCTURED_PRIMARY_GROUP_COUNT,
        "control_primary_group_count": CONTROL_PRIMARY_GROUP_COUNT,
        "scale_floor": SCALE_FLOOR,
        "permutation_draws": PERMUTATION_DRAWS,
        "permutation_seed": PERMUTATION_SEED,
        "permutation_alpha": PERMUTATION_ALPHA,
        "max_condition_number": MAX_CONDITION_NUMBER,
        "min_feature_std": MIN_FEATURE_STD,
        "max_abs_correlation": MAX_ABS_CORRELATION,
        "min_primary_structured_fraction": MIN_PRIMARY_STRUCTURED_FRACTION,
        "flat_feature_names": list(FLAT_FEATURE_NAMES),
        "required_controls": list(REQUIRED_CONTROLS),
        "active_parameter_count": ACTIVE_PARAMETER_COUNT,
        "query_count": QUERY_COUNT,
    }
    for field, expected in expected_gates.items():
        if gates.get(field) != expected:
            raise ValueError(f"Inkling2 execution protocol analysis_gates.{field} drifted")
    package = protocol.get("package_contract")
    if not isinstance(package, Mapping):
        raise ValueError("Inkling2 execution protocol package contract is missing")
    if (
        package.get("exact_files") != [PACKAGE_ROLES[role] for role in PACKAGE_ROLES]
        or package.get("complete_file_count") != 6
        or package.get("atomic_publish_required") is not True
        or package.get("manifest_written_last") is not True
        or package.get("raw_payloads_persisted") is not False
        or package.get("symlinks_forbidden") is not True
    ):
        raise ValueError("Inkling2 execution protocol package contract drifted")
    return {
        "schema_version": PROTOCOL_VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "protocol_id": str(protocol["protocol_id"]),
        "canonical_sha256": PROTOCOL_CANONICAL_SHA256,
        "experiment_set_contract_id": CONTRACT_ID,
        "model_id": observer.MODEL_ID,
        "cell_count": 9,
        "opened_group_count": 26,
        "authorization_flag": AUTHORIZATION_FLAG,
        "execution_authorized": False,
    }


def verify_prompt_roster(
    protocol: Mapping[str, Any], *, repo_root: Path
) -> list[dict[str, Any]]:
    from neural_geometry.prompt_sets import load_prompt_set
    from neural_geometry.smoke_gpt2 import distance_unit_metadata

    rows: list[dict[str, Any]] = []
    for entry in protocol["prompt_roster"]:
        prompt_set = load_prompt_set(repo_root, str(entry["prompt_set_id"]))
        if prompt_set.checksum != entry["prompt_set_sha256"]:
            raise ValueError(
                f"prompt set digest drifted: {entry['prompt_set_id']}"
            )
        prompt_text_sha256s = [
            canonical_text_sha256(text) for text in prompt_set.prompt_texts
        ]
        sequence_sha = canonical_prompt_sequence_sha256(
            prompt_set.prompt_records, index_field="cycle_index"
        )
        units = distance_unit_metadata(prompt_set)
        if (
            len(prompt_set.prompt_texts) != int(entry["prompt_count"])
            or len(units.unit_ids) != int(entry["unit_count"])
            or sequence_sha != entry["prompt_sequence_sha256"]
        ):
            raise ValueError(
                f"prompt roster entry drifted: {entry['prompt_set_id']}"
            )
        rows.append(
            {
                **dict(entry),
                "prompt_set": prompt_set,
                "prompt_text_sha256s": prompt_text_sha256s,
            }
        )
    return rows


def tokenize_prompt(processor: Any, text: str) -> np.ndarray:
    encoded = processor(text=[text], padding=False, add_special_tokens=False)
    input_ids = np.asarray(encoded["input_ids"])
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        raise ValueError("Inkling2 tokenizer must return one non-empty token row")
    return input_ids


def _determinism_check(
    text_model_call: Callable[..., Any],
    processor: Any,
    prompt_text: str,
    capture_visits: Sequence[int],
    *,
    input_converter: Callable[[np.ndarray], Any],
    state_converter: Callable[[Any], Any],
) -> dict[str, Any]:
    token_ids = tokenize_prompt(processor, prompt_text)
    first = observer.capture_visit_states(
        text_model_call,
        input_converter(token_ids),
        capture_visits,
        state_converter=state_converter,
    )
    second = observer.capture_visit_states(
        text_model_call,
        input_converter(token_ids),
        capture_visits,
        state_converter=state_converter,
    )
    max_difference = 0.0
    for visit in capture_visits:
        difference = float(
            np.max(np.abs(first[int(visit)] - second[int(visit)]))
        )
        max_difference = max(max_difference, difference)
    return {
        "checked": True,
        "capture_visits": sorted(int(visit) for visit in capture_visits),
        "max_absolute_difference": max_difference,
        "passed": max_difference == 0.0,
    }


def compute_group_vectors(
    *,
    model: Any,
    processor: Any,
    roster_rows: Sequence[Mapping[str, Any]],
    capture_visits: Sequence[int],
    input_converter: Callable[[np.ndarray], Any],
    state_converter: Callable[[Any], Any],
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    text_model_call = getattr(model, "language_model", model)
    visits = sorted(int(visit) for visit in capture_visits)
    if visits != [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]:
        raise ValueError("Inkling2 capture visits drifted")
    started = time.perf_counter()
    group_rows: list[dict[str, Any]] = []
    active_token_total = 0
    prompt_total = 0
    for index, row in enumerate(roster_rows):
        prompt_set = row["prompt_set"]
        per_visit_states: dict[str, list[np.ndarray]] = {
            str(visit): [] for visit in visits
        }
        penultimate_states: list[np.ndarray] = []
        active_tokens = 0
        for prompt_text in prompt_set.prompt_texts:
            token_ids = tokenize_prompt(processor, prompt_text)
            active_tokens += int(token_ids.shape[1])
            states = observer.capture_visit_states(
                text_model_call,
                input_converter(token_ids),
                visits,
                state_converter=state_converter,
            )
            for visit in visits:
                per_visit_states[str(visit)].append(states[visit][0, -1, :])
            visit24 = states[24]
            if visit24.shape[1] < 2:
                raise ValueError("penultimate observer requires at least two tokens")
            penultimate_states.append(visit24[0, -2, :])
        active_token_total += active_tokens
        prompt_total += len(prompt_set.prompt_ids)
        final_vectors: dict[str, list[float]] = {}
        final_flat: dict[str, list[float]] = {}
        final_scale: dict[str, float] = {}
        for visit in visits:
            prompt_states = np.stack(per_visit_states[str(visit)], axis=0)
            vector, metadata = observer.formal_v1_vector_from_prompt_states(
                prompt_states, prompt_set
            )
            final_vectors[str(visit)] = vector
            final_scale[str(visit)] = float(metadata["scale_fit"])
            unit_states, _ = observer.aggregate_unit_states(prompt_states, prompt_set)
            final_flat[str(visit)] = compute_flat_features(unit_states)
        penultimate_vector, penultimate_metadata = (
            observer.formal_v1_vector_from_prompt_states(
                np.stack(penultimate_states, axis=0), prompt_set
            )
        )
        penultimate_units, _ = observer.aggregate_unit_states(
            np.stack(penultimate_states, axis=0), prompt_set
        )
        unit_count = len(penultimate_units)
        group_row = {
            "schema_version": GROUP_VECTORS_SCHEMA_VERSION,
            "group_id": str(row["group_id"]),
            "prompt_set_id": str(row["prompt_set_id"]),
            "role": str(row["role"]),
            "is_negative_control": bool(row["is_negative_control"]),
            "family_component_id": str(row["family_component_id"]),
            "prompt_count": int(row["prompt_count"]),
            "unit_count": int(row["unit_count"]),
            "active_token_count": int(active_tokens),
            "pair_count": int(penultimate_metadata["pair_count"]),
            "prompt_set_sha256": str(row["prompt_set_sha256"]),
            "prompt_sequence_sha256": str(row["prompt_sequence_sha256"]),
            "prompt_text_sha256s": list(row["prompt_text_sha256s"]),
            "vectors": {
                "final": final_vectors,
                "penultimate": {"24": penultimate_vector},
            },
            "flat_features": {
                "final": final_flat,
                "penultimate": {"24": compute_flat_features(penultimate_units)},
            },
            "scale_fit": {
                "final": final_scale,
                "penultimate": {"24": float(penultimate_metadata["scale_fit"])},
            },
        }
        if unit_count != int(row["unit_count"]):
            raise ValueError("captured unit count drifted from the roster")
        group_rows.append(group_row)
        if progress is not None:
            progress(
                {
                    "phase": "group",
                    "index": index + 1,
                    "group_id": row["group_id"],
                    "active_tokens": active_tokens,
                    "visit24_vector": final_vectors["24"],
                    "visit48_vector": final_vectors["48"],
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }
            )
    return group_rows, {
        "seconds": time.perf_counter() - started,
        "prompt_count": prompt_total,
        "active_token_count": active_token_total,
    }


def _records_from_group_rows(
    group_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    records = []
    for row in sorted(group_rows, key=lambda item: str(item["group_id"])):
        records.append(
            {
                "group_id": row["group_id"],
                "prompt_set_id": row["prompt_set_id"],
                "role": row["role"],
                "is_negative_control": row["is_negative_control"],
                "family_component_id": row["family_component_id"],
                "prompt_text_sha256s": row["prompt_text_sha256s"],
                "prompt_sequence_sha256": row["prompt_sequence_sha256"],
                "prompt_count": row["prompt_count"],
                "unit_count": row["unit_count"],
                "active_token_count": row["active_token_count"],
                "pair_count": row["pair_count"],
                "input_vector": row["vectors"]["final"]["24"],
                "target_vector": row["vectors"]["final"]["48"],
                "flat_feature_vector": row["flat_features"]["final"]["24"],
            }
        )
    return records


def _analysis_inputs(
    group_rows: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[str, dict[str, dict[int, list[float]]]],
    dict[str, dict[str, dict[int, list[float]]]],
    dict[str, int],
]:
    vectors: dict[str, dict[str, dict[int, list[float]]]] = {}
    flats: dict[str, dict[str, dict[int, list[float]]]] = {}
    active_tokens: dict[str, int] = {}
    for row in group_rows:
        group_id = str(row["group_id"])
        vectors[group_id] = {
            "final": {int(k): list(v) for k, v in row["vectors"]["final"].items()},
            "penultimate": {
                int(k): list(v) for k, v in row["vectors"]["penultimate"].items()
            },
        }
        flats[group_id] = {
            "final": {int(k): list(v) for k, v in row["flat_features"]["final"].items()},
            "penultimate": {
                int(k): list(v)
                for k, v in row["flat_features"]["penultimate"].items()
            },
        }
        active_tokens[group_id] = int(row["active_token_count"])
    return vectors, flats, active_tokens


def _artifact_hashes(package_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        role: {
            "path": PACKAGE_ROLES[role],
            "sha256": sha256_file(package_dir / PACKAGE_ROLES[role]),
            "size_bytes": (package_dir / PACKAGE_ROLES[role]).stat().st_size,
        }
        for role in ARTIFACT_ROLES
    }


def validate_package(
    *, package_dir: Path, protocol_path: Path, repo_root: Path
) -> dict[str, Any]:
    package_dir = Path(package_dir).resolve()
    if not package_dir.is_dir():
        raise ValueError(f"Inkling2 package missing: {package_dir}")
    if any(path.is_symlink() for path in package_dir.rglob("*")):
        raise ValueError("Inkling2 package contains symlinks")
    observed = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    expected = set(PACKAGE_ROLES.values())
    if observed != expected:
        raise ValueError("Inkling2 package file set is not exact")
    protocol = load_json(protocol_path)
    validate_protocol(protocol, repo_root=repo_root)
    manifest = load_json(package_dir / PACKAGE_ROLES["manifest"])
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("protocol_id") != protocol["protocol_id"]
        or manifest.get("protocol_canonical_sha256") != PROTOCOL_CANONICAL_SHA256
        or manifest.get("experiment_set_contract_id") != CONTRACT_ID
        or not isinstance(manifest.get("package_id"), str)
        or not manifest.get("package_id")
        or manifest.get("one_shot_run_id") != protocol["reserved_run_id"]
        or manifest.get("record_count") != 26
        or manifest.get("cell_count") != 9
        or manifest.get("complete") is not True
        or manifest.get("atomic_publish") is not True
        or manifest.get("manifest_written_last") is not True
        or manifest.get("authorization_consumed") is not True
        or manifest.get("replication_opened") is not False
        or manifest.get("retry_under_same_protocol_authorized") is not False
        or manifest.get("claims_not_supported") != protocol["claims_not_supported"]
    ):
        raise ValueError("Inkling2 manifest boundary drifted")
    if manifest.get("artifacts") != _artifact_hashes(package_dir):
        raise ValueError("Inkling2 artifact binding failed")

    group_rows = [
        json.loads(line)
        for line in (package_dir / PACKAGE_ROLES["group_metric_vectors"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if len(group_rows) != 26:
        raise ValueError("Inkling2 group metric vector roster drifted")
    if any(row.get("schema_version") != GROUP_VECTORS_SCHEMA_VERSION for row in group_rows):
        raise ValueError("Inkling2 group metric vector schema drifted")
    stored_g4 = load_json(package_dir / PACKAGE_ROLES["g4_result"])
    stored_g5 = load_json(package_dir / PACKAGE_ROLES["g5_result"])
    stored_summary = load_json(package_dir / PACKAGE_ROLES["summary"])
    records = _records_from_group_rows(group_rows)
    replayed_g4 = analyze_inkling_g4(records)
    if canonical_json_sha256(replayed_g4) != canonical_json_sha256(stored_g4):
        raise ValueError("Inkling2 G4 deterministic replay disagrees")
    vectors, flats, active_tokens = _analysis_inputs(group_rows)
    replayed_g5 = evaluate_inkling_g5_cells(
        g4_result=replayed_g4,
        groups=records,
        cells=protocol["cells"],
        vectors_by_group=vectors,
        flat_features_by_group=flats,
        active_token_counts=active_tokens,
    )
    if canonical_json_sha256(replayed_g5) != canonical_json_sha256(stored_g5):
        raise ValueError("Inkling2 G5 deterministic replay disagrees")
    if (
        stored_summary.get("classification_counts")
        != replayed_g5["classification_counts"]
        or stored_summary.get("candidate_final_token_cell_count")
        != replayed_g5["candidate_final_token_cell_count"]
        or stored_summary.get("scientific_candidate_found")
        != replayed_g5["scientific_candidate_found"]
        or stored_summary.get("g4_predictive_pass") != replayed_g4["predictive_pass"]
        or stored_summary.get("g4_coupled_family_permutation_pass")
        != replayed_g4["coupled_family_permutation_pass"]
        or stored_summary.get("g4_confirmatory_pass")
        != replayed_g4["confirmatory_pass"]
        or stored_summary.get("g4_primary_macro_error")
        != replayed_g4["candidate"]["evaluation"]["macro_error"]
        or stored_summary.get("replication_opened") is not False
        or stored_summary.get("retry_under_same_protocol_authorized") is not False
    ):
        raise ValueError("Inkling2 summary disagrees with replayed analysis")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "package_id": manifest["package_id"],
        "one_shot_run_id": manifest["one_shot_run_id"],
        "group_count": 26,
        "cell_count": 9,
        "g4_predictive_pass": replayed_g4["predictive_pass"],
        "g4_primary_macro_error": replayed_g4["candidate"]["evaluation"]["macro_error"],
        "candidate_final_token_cell_count": replayed_g5[
            "candidate_final_token_cell_count"
        ],
        "scientific_candidate_found": replayed_g5["scientific_candidate_found"],
        "classification_counts": replayed_g5["classification_counts"],
        "replication_opened": False,
    }


def run_experiment(
    args: argparse.Namespace,
    *,
    model_loader: Callable[[Path], tuple[Any, Any]] | None = None,
    state_converter: Callable[[Any], Any] | None = None,
    input_converter: Callable[[np.ndarray], Any] | None = None,
    model_directory_validator: Callable[..., dict[str, Any]] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if not bool(getattr(args, "authorize_inkling2_experiment_one_shot_v2", False)):
        raise RuntimeError(
            f"refusing to run the Inkling-2-Mini experiment without {AUTHORIZATION_FLAG}"
        )
    repo_root = Path(args.repo_root).resolve()
    protocol_path = Path(args.protocol).resolve()
    model_dir = Path(args.model_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    attempt_path = Path(args.attempt_receipt).expanduser().resolve()
    failure_path = Path(args.failure_receipt).expanduser().resolve()
    for path in (output_dir, attempt_path, failure_path):
        assert_outside_repo(path, repo_root)
    if len({output_dir, attempt_path, failure_path}) != 3:
        raise ValueError("Inkling2 output and receipt paths must be distinct")
    if output_dir.exists() or attempt_path.exists() or failure_path.exists():
        raise FileExistsError(
            "Inkling2 output, attempt receipt, or failure receipt already exists"
        )

    protocol = load_json(protocol_path)
    protocol_report = validate_protocol(protocol, repo_root=repo_root)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    config_report = observer.validate_model_config(config)
    if not config_report["valid"]:
        raise ValueError(
            f"Inkling2 model config drifted: {config_report['errors']}"
        )
    if model_directory_validator is None:
        model_directory_validator = observer.validate_model_directory
    directory_report = model_directory_validator(model_dir, verify_digests=True)
    roster_rows = verify_prompt_roster(protocol, repo_root=repo_root)

    if model_loader is None:
        model_loader = load_omlx_model
    if state_converter is None:
        state_converter = _mlx_float32
    if input_converter is None:
        input_converter = _mlx_array

    for path in (attempt_path, failure_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    attempt = {
        "schema_version": ATTEMPT_SCHEMA_VERSION,
        "one_shot_run_id": protocol["reserved_run_id"],
        "protocol_id": protocol["protocol_id"],
        "protocol_canonical_sha256": PROTOCOL_CANONICAL_SHA256,
        "protocol_file_sha256": sha256_file(protocol_path),
        "attempt_started_at": started_at,
        "authorization_consumed": True,
        "model_load_is_next_guarded_action": True,
        "replication_authorized": False,
        "retry_under_same_protocol_authorized": False,
    }
    write_json_atomic_new(attempt_path, attempt)

    staging: Path | None = None
    try:
        load_started = time.perf_counter()
        model, processor = model_loader(model_dir)
        model_load_seconds = time.perf_counter() - load_started

        capture_visits = [
            *protocol["visits"]["capture_layer_ids"],
            int(protocol["visits"]["final_readout_index"]),
        ]
        first_prompt = roster_rows[0]["prompt_set"].prompt_texts[0]
        determinism = _determinism_check(
            getattr(model, "language_model", model),
            processor,
            first_prompt,
            capture_visits,
            input_converter=input_converter,
            state_converter=state_converter,
        )
        if not determinism["passed"]:
            raise ValueError("Inkling2 repeated-forward determinism check failed")

        group_rows, generation = compute_group_vectors(
            model=model,
            processor=processor,
            roster_rows=roster_rows,
            capture_visits=capture_visits,
            input_converter=input_converter,
            state_converter=state_converter,
            progress=progress,
        )
        records = _records_from_group_rows(group_rows)
        vectors, flats, active_tokens = _analysis_inputs(group_rows)
        analysis_started = time.perf_counter()
        g4_result = analyze_inkling_g4(records)
        g5_result = evaluate_inkling_g5_cells(
            g4_result=g4_result,
            groups=records,
            cells=protocol["cells"],
            vectors_by_group=vectors,
            flat_features_by_group=flats,
            active_token_counts=active_tokens,
        )
        analysis_seconds = time.perf_counter() - analysis_started

        completed_at = utc_now()
        package_id = f"inkling2-experiment-{uuid.uuid4()}"
        plan = {
            "schema_version": PLAN_SCHEMA_VERSION,
            "one_shot_run_id": protocol["reserved_run_id"],
            "protocol_id": protocol["protocol_id"],
            "protocol_canonical_sha256": PROTOCOL_CANONICAL_SHA256,
            "protocol_file_sha256": sha256_file(protocol_path),
            "experiment_set_contract_id": CONTRACT_ID,
            "experiment_set_contract_canonical_sha256": CONTRACT_CANONICAL_SHA256,
            "model_id": observer.MODEL_ID,
            "model_directory_outside_git": str(model_dir),
            "model_config_validation": config_report,
            "model_directory_validation": {
                "valid": directory_report["valid"],
                "file_count": directory_report["file_count"],
                "total_size_bytes": directory_report["total_size_bytes"],
                "digests_verified": directory_report["digests_verified"],
            },
            "protocol_validation": protocol_report,
            "host": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "capture_visits": capture_visits,
            "cells": [dict(cell) for cell in protocol["cells"]],
            "determinism_check": determinism,
            "started_at": started_at,
            "completed_at": completed_at,
            "timings": {
                "model_load_seconds": model_load_seconds,
                "generation_seconds": generation["seconds"],
                "analysis_seconds": analysis_seconds,
                "prompt_count": generation["prompt_count"],
                "active_token_count": generation["active_token_count"],
            },
            "raw_payloads_persisted": False,
            "prompt_text_persisted": False,
            "hidden_states_persisted": False,
            "logits_persisted": False,
        }
        summary = {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "package_id": package_id,
            "one_shot_run_id": protocol["reserved_run_id"],
            "model_id": observer.MODEL_ID,
            "g4_predictive_pass": g4_result["predictive_pass"],
            "g4_within_tolerance_pass": g4_result["within_tolerance_pass"],
            "g4_coupled_family_permutation_pass": g4_result[
                "coupled_family_permutation_pass"
            ],
            "g4_confirmatory_pass": g4_result["confirmatory_pass"],
            "g4_primary_macro_error": g4_result["candidate"]["evaluation"][
                "macro_error"
            ],
            "g4_selected_penalty": g4_result["candidate"]["selected_penalty"],
            "g4_groups_within_tolerance": g4_result["groups_within_tolerance"],
            "classification_counts": g5_result["classification_counts"],
            "candidate_final_token_cell_count": g5_result[
                "candidate_final_token_cell_count"
            ],
            "scientific_candidate_found": g5_result["scientific_candidate_found"],
            "replication_opened": False,
            "retry_under_same_protocol_authorized": False,
            "authorization_consumed": True,
            "evidence_stage": "E2" if g5_result["scientific_candidate_found"] else "E1",
            "claim_classification": (
                "exact_opened_roster_inkling2_localization_result_no_fresh_prompt_"
                "scaling_allometry_mechanism_resonance_or_product_claim"
            ),
        }
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(prefix=f".{output_dir.name}.partial-", dir=output_dir.parent)
        )
        write_json(staging / PACKAGE_ROLES["plan"], plan)
        write_jsonl(staging / PACKAGE_ROLES["group_metric_vectors"], group_rows)
        write_json(staging / PACKAGE_ROLES["g4_result"], g4_result)
        write_json(staging / PACKAGE_ROLES["g5_result"], g5_result)
        write_json(staging / PACKAGE_ROLES["summary"], summary)
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "package_id": package_id,
            "one_shot_run_id": protocol["reserved_run_id"],
            "protocol_id": protocol["protocol_id"],
            "protocol_canonical_sha256": PROTOCOL_CANONICAL_SHA256,
            "experiment_set_contract_id": CONTRACT_ID,
            "created_at": started_at,
            "completed_at": completed_at,
            "record_count": 26,
            "cell_count": 9,
            "artifacts": _artifact_hashes(staging),
            "complete": True,
            "atomic_publish": True,
            "manifest_written_last": True,
            "authorization_consumed": True,
            "replication_opened": False,
            "retry_under_same_protocol_authorized": False,
            "claims_not_supported": protocol["claims_not_supported"],
        }
        write_json(staging / PACKAGE_ROLES["manifest"], manifest)
        validation = validate_package(
            package_dir=staging,
            protocol_path=protocol_path,
            repo_root=repo_root,
        )
        os.replace(staging, output_dir)
        staging = None
        return validation
    except Exception as error:
        try:
            if not failure_path.exists():
                write_json_atomic_new(
                    failure_path,
                    {
                        "schema_version": FAILURE_SCHEMA_VERSION,
                        "one_shot_run_id": protocol["reserved_run_id"],
                        "protocol_canonical_sha256": PROTOCOL_CANONICAL_SHA256,
                        "failed_at": utc_now(),
                        "error_type": error.__class__.__name__,
                        "error_message": str(error),
                        "authorization_consumed": attempt_path.exists(),
                        "atomic_package_published": False,
                        "replication_opened": False,
                        "scientific_falsifier": False,
                    },
                )
        except OSError:
            pass
        raise
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the guarded one-shot Inkling-2-Mini G4/G5 experiment on the "
            "M1 Max, or replay-validate an existing package."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(observer.MODEL_DIRECTORY_OUTSIDE_GIT),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--attempt-receipt", type=Path, default=None)
    parser.add_argument("--failure-receipt", type=Path, default=None)
    parser.add_argument(
        "--authorize-inkling2-experiment-one-shot-v2",
        action="store_true",
        dest="authorize_inkling2_experiment_one_shot_v2",
        help="Explicit one-shot authorization for the Inkling-2-Mini v2 experiment.",
    )
    parser.add_argument(
        "--validate-package",
        type=Path,
        default=None,
        help="Replay-validate an existing outside-Git Inkling2 package and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.validate_package is not None:
        repo_root = Path(args.repo_root).resolve()
        protocol_path = (
            args.protocol
            if Path(args.protocol).is_absolute()
            else (repo_root / args.protocol)
        )
        validation = validate_package(
            package_dir=args.validate_package,
            protocol_path=protocol_path,
            repo_root=repo_root,
        )
        print(json.dumps(validation, indent=2, sort_keys=True))
        return 0
    if args.output_dir is None or args.attempt_receipt is None or args.failure_receipt is None:
        raise SystemExit(
            "--output-dir, --attempt-receipt, and --failure-receipt are required"
        )
    validation = run_experiment(
        args,
        progress=lambda event: print(json.dumps(event), flush=True),
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    return 0 if validation["scientific_candidate_found"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
