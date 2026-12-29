from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_geometry import inkling2_observer as observer
from neural_geometry.inkling2_module_tap_capture_v3 import (
    ARTIFACT_ROLES,
    ATTENTION_ROW_STATUS_ABSTAIN,
    ATTENTION_ROW_STATUS_MEASURED,
    AUTHORIZATION_FLAG,
    FAILURE_SCHEMA_VERSION,
    INGESTION_SCHEMA_VERSION,
    PACKAGE_ROLES,
    PROTOCOL_PATH,
    REFUSAL_SCHEMA_VERSION,
    RESERVED_RUN_ID,
    VALIDATION_SCHEMA_VERSION,
    VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES,
    VECTOR_STATUS_MEASURED,
    VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT,
    VISIT_VECTORS_SCHEMA_VERSION,
    TAP_IDS,
    load_inkling2_module_tap_package_v3,
    main,
    run_capture_v3,
    validate_capture_package_v3,
    validate_capture_protocol_v3,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_FILE = ROOT / PROTOCOL_PATH
PROMPT_TEXT_SUBSTRING = "The laboratory keeps a quiet record"
HIDDEN_SIZE = 4
PROMPT_SET_IDS = (
    "long_context_compass_cycle_v0",
    "long_context_compass_cycle_shuffled_labels_v0",
)
FULL_ATTENTION_LAYER_IDS = (5, 11, 17, 23)
PERMUTATION = np.array([5, 0, 7, 2, 4, 1, 6, 3], dtype=np.int64)
_NONDETERMINISTIC_CALL_COUNT = [0]


def _load_cycle_metadata() -> dict[str, tuple[int, int]]:
    metadata: dict[str, tuple[int, int]] = {}
    for position, prompt_set_id in enumerate(PROMPT_SET_IDS):
        payload = json.loads(
            (ROOT / "protocols" / "prompt_sets" / f"{prompt_set_id}.json").read_text(
                encoding="utf-8"
            )
        )
        for item in payload["prompts"]:
            metadata[str(item["text"])] = (int(item["cycle_index"]), position)
    return metadata


_CYCLE_METADATA = _load_cycle_metadata()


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
        length = 1382 + (digest[0] % 3) - 1
        row = [digest[i % len(digest)] % 251 for i in range(length)]
        cycle_index, group_position = _CYCLE_METADATA[value]
        row[0] = cycle_index
        row[1] = group_position
        rows.append(row)
    return {"input_ids": np.asarray(rows, dtype=np.int64)}


def _fake_directory_validator(model_dir: Path, *, verify_digests: bool = True) -> dict:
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
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(_frozen_config()), encoding="utf-8")
    return model_dir


def _softcapped_swiglu(gate, up, gcap, ucap, scale=None):
    gate_array = np.asarray(gate, dtype=np.float32)
    up_array = np.asarray(up, dtype=np.float32)
    if scale is not None:
        factor = np.asarray(scale, dtype=np.float32)
        gate_array = gate_array * factor
        up_array = up_array * factor
    return (gate_array + 0.5 * up_array).astype(np.float32)


def _v_constant(layer_index: int, kv_head: int) -> np.ndarray:
    return np.linspace(
        0.03 * (layer_index + 1) + 0.001 * kv_head,
        0.04 * (layer_index + 1) + 0.001 * kv_head,
        128,
        dtype=np.float32,
    )


def _sink_value(layer_index: int, head_index: int) -> float:
    return -0.5 - 0.001 * layer_index - 0.0001 * head_index


def _route_indices(layer_index: int, token_index: int) -> np.ndarray:
    return (
        (layer_index * 3 + token_index * 7 + np.arange(8) * 5) % 128
    ).astype(np.int64)


def _route_weights(layer_index: int, token_index: int) -> np.ndarray:
    return (
        1.0 + 0.01 * (np.arange(8) + token_index) + 0.001 * layer_index
    ).astype(np.float64)


def _route_output(layer_index: int, route_index: int) -> np.ndarray:
    values = np.arange(observer.HIDDEN_SIZE, dtype=np.float32) * 0.001
    return (
        np.float32(1.0) + np.float32(0.01 * layer_index) + np.float32(0.1 * route_index) + values
    ).astype(np.float32)


def _activation_gate_row(layer_index: int, route_index: int) -> np.ndarray:
    return (
        np.linspace(
            0.1 + 0.001 * layer_index,
            0.2 + 0.001 * layer_index,
            1152,
            dtype=np.float32,
        )
        + 0.0001 * route_index
    )


def _activation_up_row(layer_index: int, route_index: int) -> np.ndarray:
    return (
        np.linspace(
            0.3 + 0.001 * layer_index,
            0.4 + 0.001 * layer_index,
            1152,
            dtype=np.float32,
        )
        + 0.0002 * route_index
    )


def _expected_activation(layer_index: int, route_index: int) -> np.ndarray:
    return _softcapped_swiglu(
        _activation_gate_row(layer_index, route_index)[None, :],
        _activation_up_row(layer_index, route_index)[None, :],
        4.0,
        25.0,
        None,
    )[0]


class _FakeMLP:
    def __init__(self, layer_index: int, *, sorted_rows: bool = True) -> None:
        self.layer_index = layer_index
        self.sorted_rows = sorted_rows

    def route(self, x, x32=None):
        array = np.asarray(x, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        flat = array.reshape(-1, array.shape[-1])
        token_count = flat.shape[0]
        indices = np.stack(
            [_route_indices(self.layer_index, t) for t in range(token_count)]
        )
        weights = np.stack(
            [_route_weights(self.layer_index, t) for t in range(token_count)]
        )
        return indices, weights

    def unreduced(self, x, x32, *, sorted_rows=False):
        assert sorted_rows is True
        array = np.asarray(x, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        flat = array.reshape(-1, array.shape[-1])
        token_count = flat.shape[0]
        self.route(flat, None)
        outputs = np.stack(
            [_route_output(self.layer_index, k) for k in range(8)]
        )
        weights = _route_weights(self.layer_index, token_count - 1).reshape(1, 1, 8)
        if self.sorted_rows:
            gate_sorted = np.empty((8, 1152), dtype=np.float32)
            up_sorted = np.empty((8, 1152), dtype=np.float32)
            z_sorted = np.empty((8, 1, observer.HIDDEN_SIZE), dtype=np.float32)
            for k in range(8):
                gate_sorted[PERMUTATION[k]] = _activation_gate_row(self.layer_index, k)
                up_sorted[PERMUTATION[k]] = _activation_up_row(self.layer_index, k)
                z_sorted[PERMUTATION[k], 0, :] = outputs[k]
            activation = _softcapped_swiglu(
                gate_sorted, up_sorted, 4.0, 25.0, None
            )
            return z_sorted, weights, PERMUTATION
        gate_rows = np.stack(
            [_activation_gate_row(self.layer_index, k) for k in range(8)]
        )
        up_rows = np.stack(
            [_activation_up_row(self.layer_index, k) for k in range(8)]
        )
        activation = _softcapped_swiglu(gate_rows, up_rows, 4.0, 25.0, None)
        return outputs, weights, None


class _FakeLayer:
    def __init__(
        self,
        layer_index: int,
        *,
        sorted_rows: bool = True,
        corrupt_attention_output: bool = False,
        nondeterministic: bool = False,
    ) -> None:
        self.layer_index = layer_index
        self.mlp = _FakeMLP(layer_index, sorted_rows=sorted_rows)
        self.corrupt_attention_output = corrupt_attention_output
        self.nondeterministic = nondeterministic
        self._post = self._post_impl
        self._post_compiled = self._post
        self._post_exact = self._post

    def _pre(self, h, blocks, ks, vs, tau=None, messages=None):
        batch, length, _ = h.shape
        q_base = np.full(
            (batch, 24, 1, 128),
            0.01 * (self.layer_index + 1),
            dtype=np.float32,
        )
        if self.nondeterministic:
            _NONDETERMINISTIC_CALL_COUNT[0] += 1
            q_base = q_base * np.float32(1.0 + 0.001 * _NONDETERMINISTIC_CALL_COUNT[0])
        q = np.broadcast_to(q_base, (batch, 24, length, 128))
        k = np.broadcast_to(
            np.zeros((batch, 8, 1, 128), dtype=np.float32),
            (batch, 8, length, 128),
        )
        v_constant = np.stack(
            [_v_constant(self.layer_index, kv) for kv in range(8)]
        )
        v = np.broadcast_to(v_constant.reshape(1, 8, 1, 128), (batch, 8, length, 128))
        rel = np.broadcast_to(
            np.zeros((batch, 1, 24, 1024), dtype=np.float32),
            (batch, length, 24, 1024),
        )
        gate = np.broadcast_to(
            np.zeros((batch, 1, 24 * 128), dtype=np.float32),
            (batch, length, 24 * 128),
        )
        sink_vector = np.array(
            [_sink_value(self.layer_index, h_) for h_ in range(24)],
            dtype=np.float32,
        )
        sink = np.broadcast_to(sink_vector.reshape(1, 1, 24), (batch, length, 24))
        return q, k, v, rel, gate, sink, ks, vs, h

    def _reference_attention_out(self, length: int) -> np.ndarray:
        out = np.zeros((1, 24, 1, 128), dtype=np.float32)
        for h in range(24):
            kv = h // 3
            n_visible = (
                length
                if self.layer_index in FULL_ATTENTION_LAYER_IDS
                else min(length, 1024)
            )
            sink = _sink_value(self.layer_index, h)
            p_key_sum = float(n_visible) / (math.exp(sink) + float(n_visible))
            out[0, h, 0, :] = _v_constant(self.layer_index, kv) * np.float32(
                p_key_sum
            )
        if self.corrupt_attention_output:
            out = out * np.float32(2.0)
        return out

    def _post_attn(self, out, gate, h_in, mlp_blocks, s2, messages=None):
        residual = np.asarray(h_in, dtype=np.float32) + 0.25
        x = residual + 1.0
        return residual, x, x, s2

    def _post_mlp(self, residual, z, zw, s3, h_in, rows):
        return np.asarray(residual, dtype=np.float32) + 0.5, s3

    def _post_impl(self, out, gate, h_in, mlp_blocks, s2, s3, messages=None):
        residual, x, x32, s2 = self._post_attn(
            out, gate, h_in, mlp_blocks, s2, messages
        )
        z, zw, rows = self.mlp.unreduced(x, x32, sorted_rows=True)
        h_out, s3 = self._post_mlp(residual, z, zw, s3, h_in, rows)
        return h_out, s2, s3

    def __call__(self, h, blocks, cache=None, bank=None, tau=None):
        q, k, v, rel, gate, sink, ks, vs, h_n = self._pre(
            h, blocks, None, None, None, None
        )
        out = self._reference_attention_out(h.shape[1])
        result, _, _ = self._post_compiled(
            out, gate, h, blocks, None, None, None
        )
        return result


class _FakeInklingModel:
    def __init__(
        self,
        *,
        degenerate_visit0: bool = False,
        corrupt_attention_output: bool = False,
        nondeterministic: bool = False,
        sorted_rows: bool = True,
    ) -> None:
        self.degenerate_visit0 = degenerate_visit0
        self.calls = 0
        self.layers = [
            _FakeLayer(
                index,
                sorted_rows=sorted_rows,
                corrupt_attention_output=corrupt_attention_output,
                nondeterministic=nondeterministic,
            )
            for index in range(24)
        ]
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
        prompt_signal = self._prompt_signal(ids)
        h = np.ones_like(prompt_signal) if self.degenerate_visit0 else prompt_signal
        blocks = []
        for visit_index, (layer_index, _pass_index) in enumerate(self.schedule):
            if self.degenerate_visit0 and visit_index == 1:
                h = prompt_signal
            h = self.layers[layer_index](h, blocks)
        return SimpleNamespace(hidden_states=[h * 0.5])


def _make_args(tmp_path: Path, *, authorized: bool = True) -> argparse.Namespace:
    return argparse.Namespace(
        repo_root=ROOT,
        protocol=PROTOCOL_FILE,
        model_dir=_make_model_dir(tmp_path),
        output_dir=tmp_path / "outside" / "package",
        attempt_receipt=tmp_path / "outside" / "attempt-receipt.json",
        failure_receipt=tmp_path / "outside" / "failure-receipt.json",
        authorize_inkling2_module_tap_capture_one_shot_v3=authorized,
    )


def _run_fake_capture(
    tmp_path: Path,
    *,
    degenerate_visit0: bool = False,
    corrupt_attention_output: bool = False,
    sorted_rows: bool = True,
    progress=None,
):
    args = _make_args(tmp_path)
    fake_model = _FakeInklingModel(
        degenerate_visit0=degenerate_visit0,
        corrupt_attention_output=corrupt_attention_output,
        sorted_rows=sorted_rows,
    )
    validation = run_capture_v3(
        args,
        model_loader=lambda _: (fake_model, _fake_processor),
        state_converter=lambda state: state,
        input_converter=lambda array: array,
        model_directory_validator=_fake_directory_validator,
        progress=progress,
    )
    return args, validation, fake_model


def _read_vector_rows(package_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (package_dir / PACKAGE_ROLES["visit_vectors"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]


def _write_vector_rows(package_dir: Path, rows: list[dict]) -> None:
    (package_dir / PACKAGE_ROLES["visit_vectors"]).write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _refresh_manifest_artifacts(package_dir: Path) -> None:
    manifest_path = package_dir / PACKAGE_ROLES["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = {}
    for role in ARTIFACT_ROLES:
        path = package_dir / PACKAGE_ROLES[role]
        artifacts[role] = {
            "path": PACKAGE_ROLES[role],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }
    manifest["artifacts"] = artifacts
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_protocol_v3_validates_with_no_authority():
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    report = validate_capture_protocol_v3(protocol, repo_root=ROOT)
    assert report["valid"] is True
    assert report["protocol_id"] == "neural_geometry_inkling2_module_tap_capture_protocol_v3"
    assert report["authorization_flag"] == AUTHORIZATION_FLAG
    assert report["reserved_run_id"] == RESERVED_RUN_ID
    assert report["tap_ids"] == list(TAP_IDS)
    assert report["state_tap_visit_count_per_group"] == 145
    assert report["aggregate_tap_visit_count_per_group"] == 240
    assert report["tap_visit_count_per_group"] == 385
    assert report["execution_authorized"] is False
    assert report["authorization_consumed"] is False
    bad = copy.deepcopy(protocol)
    bad["reserved_run_id"] = "tampered"
    with pytest.raises(ValueError, match="protocol_field_mismatch:reserved_run_id"):
        validate_capture_protocol_v3(bad, repo_root=ROOT)


def test_authorization_flag_is_checked_before_paths_and_model_load(tmp_path, capsys):
    missing = tmp_path / "does-not-exist"
    exit_code = main(
        [
            "--repo-root",
            str(ROOT),
            "--protocol",
            str(missing / "protocol.json"),
            "--model-dir",
            str(missing / "model"),
            "--output-dir",
            str(missing / "package"),
            "--attempt-receipt",
            str(missing / "attempt.json"),
            "--failure-receipt",
            str(missing / "failure.json"),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    refusal = json.loads(captured.out)
    assert refusal["schema_version"] == REFUSAL_SCHEMA_VERSION
    assert refusal["authorized"] is False
    assert refusal["refusal"] == "missing_authorization_flag"
    assert refusal["authorization_flag"] == AUTHORIZATION_FLAG
    assert refusal["model_access_performed"] is False
    assert not missing.exists()


def test_run_capture_v3_requires_authorization_flag(tmp_path):
    args = _make_args(tmp_path, authorized=False)
    with pytest.raises(RuntimeError, match="refusing to run"):
        run_capture_v3(args)


def test_end_to_end_fake_neuron_head_capture(tmp_path):
    progress = []
    args, validation, _model = _run_fake_capture(tmp_path, progress=progress.append)
    assert validation["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert validation["valid"] is True
    assert validation["capture_executed"] is True
    assert validation["group_count"] == 2
    assert validation["visit_state_count"] == 49
    assert validation["prompt_count"] == 16
    assert validation["min_prompt_token_count"] > 1024
    assert validation["sliding_window_size"] == 1024
    assert validation["all_prompts_exceed_sliding_window"] is True
    assert validation["state_tap_ids"] == ["visit_entry", "post_attention", "post_mlp"]
    assert validation["aggregate_tap_ids"] == [
        "moe_routing",
        "attention_heads",
        "expert_contribution",
        "attention_rows",
        "mlp_neurons",
    ]
    assert validation["tap_ids"] == list(TAP_IDS)
    assert validation["state_tap_visit_count_per_group"] == 145
    assert validation["aggregate_tap_visit_count_per_group"] == 240
    assert validation["tap_visit_count_per_group"] == 385
    assert validation["measured_vector_count"] == 2 * 145
    assert validation["abstained_vector_count"] == 0
    assert validation["not_applicable_count"] == 4
    assert validation["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 2 * 145,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 4,
    }
    assert validation["routing_visit_count_per_group"] == 48
    assert validation["routing_observation_count"] == 768
    assert validation["aggregate_observation_count"] == 480
    assert validation["attention_head_observation_count"] == 2304
    assert validation["attention_row_measured_head_observation_count"] == 2304
    assert validation["attention_row_abstained_head_observation_count"] == 0
    assert validation["expert_contribution_observation_count"] == 12288
    assert validation["mlp_neuron_visit_count"] == 96
    assert validation["mlp_neuron_expert_observation_count"] == 12288
    assert validation["authorization_consumed"] is True
    assert validation["replication_opened"] is False
    assert validation["retry_under_same_protocol_authorized"] is False
    assert validation["analysis_performed"] is False
    assert validation["atlas_admission_established"] is False
    assert validation["scientific_claim_ready"] is False
    assert validation["evidence_stage"] == "E1"

    assert len(progress) == 2
    for event in progress:
        assert event["phase"] == "group"
        assert event["aggregate_observation_count"] == 240
        assert PROMPT_TEXT_SUBSTRING not in json.dumps(event)

    assert args.output_dir.is_dir()
    assert args.attempt_receipt.is_file()
    assert not args.failure_receipt.exists()
    assert {path.name for path in args.output_dir.iterdir()} == set(PACKAGE_ROLES.values())

    rows = _read_vector_rows(args.output_dir)
    assert len(rows) == 2
    schedule = observer.build_visit_schedule()
    for row in rows:
        assert row["schema_version"] == VISIT_VECTORS_SCHEMA_VERSION
        assert row["aggregate_observation_count"] == 240
        assert row["attention_head_observation_count"] == 1152
        assert row["attention_row_measured_head_observation_count"] == 1152
        assert row["attention_row_abstained_head_observation_count"] == 0
        assert row["expert_contribution_observation_count"] == 6144
        assert row["mlp_neuron_visit_count"] == 48
        assert row["mlp_neuron_expert_observation_count"] == 6144

        heads = row["attention_heads"]
        assert heads["schema_version"] == "sno.inkling2_attention_head_summary.v1"
        assert set(heads["per_visit"]) == {str(v) for v in range(48)}
        for visit in range(48):
            visit_payload = heads["per_visit"][str(visit)]
            assert len(visit_payload["heads"]) == 24
            assert sorted(visit_payload["head_rank_by_mean_output_norm"]) == list(range(24))
            assert visit_payload["sliding"] == (
                schedule[visit][0] not in FULL_ATTENTION_LAYER_IDS
            )

        expert_payload = row["expert_contribution"]
        assert set(expert_payload["per_visit"]) == {str(v) for v in range(48)}
        for visit in range(48):
            visit_payload = expert_payload["per_visit"][str(visit)]
            assert len(visit_payload["experts"]) == 128
            assert sum(item["selection_count"] for item in visit_payload["experts"]) == 64

        attention_rows = row["attention_rows"]
        assert set(attention_rows["per_visit"]) == {str(v) for v in range(48)}
        for visit in range(48):
            visit_payload = attention_rows["per_visit"][str(visit)]
            assert len(visit_payload["heads"]) == 24
            assert all(
                head["status"] == ATTENTION_ROW_STATUS_MEASURED
                for head in visit_payload["heads"]
            )
            assert visit_payload["sliding"] == (
                schedule[visit][0] not in FULL_ATTENTION_LAYER_IDS
            )
            assert visit_payload["window"] == (
                1024 if visit_payload["sliding"] else 0
            )

        neurons = row["mlp_neurons"]
        assert set(neurons["per_visit"]) == {str(v) for v in range(48)}
        for visit in range(48):
            visit_payload = neurons["per_visit"][str(visit)]
            assert len(visit_payload["per_expert"]) == 128
            assert len(visit_payload["top_neurons"]) <= 16

    all_text = "".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in args.output_dir.iterdir()
        if path.is_file()
    )
    assert PROMPT_TEXT_SUBSTRING not in all_text

    replayed = validate_capture_package_v3(
        package_dir=args.output_dir,
        protocol_path=PROTOCOL_FILE,
        repo_root=ROOT,
    )
    assert replayed["valid"] is True
    assert replayed["package_id"] == validation["package_id"]
    assert replayed["attention_row_measured_head_observation_count"] == 2304

    ingested = load_inkling2_module_tap_package_v3(
        args.output_dir, repo_root=ROOT, protocol_path=PROTOCOL_FILE
    )
    assert ingested["schema_version"] == INGESTION_SCHEMA_VERSION
    assert ingested["valid"] is True
    assert set(ingested["payloads"]) == {"plan", "rows", "summary", "manifest"}
    assert len(ingested["payloads"]["rows"]) == 2
    assert set(ingested["files"]) == {"plan", "visit_vectors", "summary", "manifest"}


def test_end_to_end_fake_capture_abstains_on_degenerate_visit_zero(tmp_path):
    args, validation, _model = _run_fake_capture(tmp_path, degenerate_visit0=True)
    assert validation["valid"] is True
    assert validation["capture_executed"] is True
    assert validation["measured_vector_count"] == 2 * 142
    assert validation["abstained_vector_count"] == 2 * 3
    assert validation["not_applicable_count"] == 2 * 2
    assert validation["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 2 * 142,
        VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES: 2 * 3,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 2 * 2,
    }
    rows = _read_vector_rows(args.output_dir)
    assert len(rows) == 2
    for row in rows:
        for tap in ("visit_entry", "post_attention", "post_mlp"):
            assert (
                row["taps"][tap]["vector_status"]["0"]
                == VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
            )
    replayed = validate_capture_package_v3(
        package_dir=args.output_dir,
        protocol_path=PROTOCOL_FILE,
        repo_root=ROOT,
    )
    assert replayed["valid"] is True
    assert replayed["measured_vector_count"] == 2 * 142


def test_attention_row_equivalence_failure_abstains_heads(tmp_path):
    args, validation, _model = _run_fake_capture(
        tmp_path, corrupt_attention_output=True
    )
    assert validation["valid"] is True
    assert validation["attention_row_measured_head_observation_count"] == 0
    assert validation["attention_row_abstained_head_observation_count"] == 2304
    rows = _read_vector_rows(args.output_dir)
    for row in rows:
        assert row["attention_row_measured_head_observation_count"] == 0
        assert row["attention_row_abstained_head_observation_count"] == 1152
        for visit_payload in row["attention_rows"]["per_visit"].values():
            for head in visit_payload["heads"]:
                assert head["status"] == ATTENTION_ROW_STATUS_ABSTAIN
                assert head["measured_prompt_count"] == 0
                assert head["entropy_nats_mean"] is None
                assert head["entropy_nats_max"] is None


def test_neuron_head_v3_package_tamper_rejected(tmp_path):
    args, _validation, _model = _run_fake_capture(tmp_path)
    valid_package = args.output_dir

    # Without refreshing manifest: artifact binding must fail.
    altered = tmp_path / "altered"
    shutil.copytree(valid_package, altered)
    rows = _read_vector_rows(altered)
    rows[0]["attention_heads"]["per_visit"]["0"]["heads"][0]["output_norm_mean"] += 1.0
    _write_vector_rows(altered, rows)
    with pytest.raises(ValueError, match="artifact binding failed"):
        validate_capture_package_v3(
            package_dir=altered,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Head rank drift with refreshed manifest artifacts.
    head_tamper = tmp_path / "head-tamper"
    shutil.copytree(valid_package, head_tamper)
    rows = _read_vector_rows(head_tamper)
    rows[0]["attention_heads"]["per_visit"]["0"]["heads"][0]["output_norm_mean"] = 99999.0
    _write_vector_rows(head_tamper, rows)
    _refresh_manifest_artifacts(head_tamper)
    with pytest.raises(ValueError, match="attention_heads"):
        validate_capture_package_v3(
            package_dir=head_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Expert selection count disagrees with moe_routing.
    expert_tamper = tmp_path / "expert-tamper"
    shutil.copytree(valid_package, expert_tamper)
    rows = _read_vector_rows(expert_tamper)
    rows[0]["expert_contribution"]["per_visit"]["0"]["experts"][0][
        "selection_count"
    ] += 1
    _write_vector_rows(expert_tamper, rows)
    _refresh_manifest_artifacts(expert_tamper)
    with pytest.raises(ValueError, match="expert_contribution"):
        validate_capture_package_v3(
            package_dir=expert_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Attention row mean exceeds max.
    row_tamper = tmp_path / "row-tamper"
    shutil.copytree(valid_package, row_tamper)
    rows = _read_vector_rows(row_tamper)
    head = rows[0]["attention_rows"]["per_visit"]["0"]["heads"][0]
    head["entropy_nats_mean"] = float(head["entropy_nats_max"]) + 10.0
    _write_vector_rows(row_tamper, rows)
    _refresh_manifest_artifacts(row_tamper)
    with pytest.raises(ValueError, match="mean exceeds max"):
        validate_capture_package_v3(
            package_dir=row_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # MLP per-expert selection count drift.
    mlp_tamper = tmp_path / "mlp-tamper"
    shutil.copytree(valid_package, mlp_tamper)
    rows = _read_vector_rows(mlp_tamper)
    rows[0]["mlp_neurons"]["per_visit"]["0"]["per_expert"][0][
        "selection_count"
    ] += 1
    _write_vector_rows(mlp_tamper, rows)
    _refresh_manifest_artifacts(mlp_tamper)
    with pytest.raises(ValueError, match="mlp_neurons"):
        validate_capture_package_v3(
            package_dir=mlp_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Extra file in package.
    extra_file = tmp_path / "extra-file"
    shutil.copytree(valid_package, extra_file)
    (extra_file / "extra.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError, match="file set is not exact"):
        validate_capture_package_v3(
            package_dir=extra_file,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )


def test_failure_receipt_preserved_on_loader_error(tmp_path):
    args = _make_args(tmp_path)

    def failing_loader(_):
        raise RuntimeError("boom loader")

    with pytest.raises(RuntimeError, match="boom loader"):
        run_capture_v3(
            args,
            model_loader=failing_loader,
            state_converter=lambda state: state,
            input_converter=lambda array: array,
            model_directory_validator=_fake_directory_validator,
        )
    assert args.attempt_receipt.is_file()
    assert args.failure_receipt.is_file()
    failure = json.loads(args.failure_receipt.read_text(encoding="utf-8"))
    assert failure["schema_version"] == FAILURE_SCHEMA_VERSION
    assert failure["authorization_consumed"] is True
    assert failure["atomic_package_published"] is False
    assert not args.output_dir.exists()


def test_determinism_failure_on_new_tap_aborts_and_preserves_failure_receipt(tmp_path):
    args = _make_args(tmp_path)
    fake_model = _FakeInklingModel(nondeterministic=True)
    with pytest.raises(ValueError, match="determinism"):
        run_capture_v3(
            args,
            model_loader=lambda _: (fake_model, _fake_processor),
            state_converter=lambda state: state,
            input_converter=lambda array: array,
            model_directory_validator=_fake_directory_validator,
        )
    assert args.attempt_receipt.is_file()
    assert args.failure_receipt.is_file()
    failure = json.loads(args.failure_receipt.read_text(encoding="utf-8"))
    assert failure["authorization_consumed"] is True
    assert not args.output_dir.exists()


def test_validate_protocol_cli_prints_report(capsys):
    exit_code = main(["--repo-root", str(ROOT), "--validate-protocol"])
    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["valid"] is True
    assert payload["execution_authorized"] is False
    assert payload["prompt_count"] == 16


def test_validate_package_cli_prints_report(tmp_path, capsys):
    args, _validation, _model = _run_fake_capture(tmp_path)
    exit_code = main(
        [
            "--repo-root",
            str(ROOT),
            "--protocol",
            str(PROTOCOL_FILE),
            "--validate-package",
            str(args.output_dir),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["valid"] is True
    assert payload["tap_ids"] == list(TAP_IDS)


def test_capture_v3_module_imports_no_mlx_or_omlx():
    code = (
        "import sys; "
        "import neural_geometry.inkling2_module_tap_capture_v3; "
        "assert 'mlx' not in sys.modules; "
        "assert 'omlx' not in sys.modules"
    )
    environment = dict(os.environ)
    src_path = str(ROOT / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        src_path if not existing else src_path + os.pathsep + existing
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == ""
    assert completed.stderr == ""
