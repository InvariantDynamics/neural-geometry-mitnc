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
from neural_geometry.inkling2_module_tap_capture_v4 import (
    ARTIFACT_ROLES,
    ATTENTION_ROW_PROBE_OBSERVATIONS_PER_GROUP,
    AUTHORIZATION_FLAG,
    FAILURE_SCHEMA_VERSION,
    INGESTION_SCHEMA_VERSION,
    OBSERVER_FRAME_ID,
    OFS_EVENT_TYPE,
    OFS_EXPECTED_EVENT_COUNT,
    PACKAGE_ROLES,
    POSITION_STRATUM_COUNT,
    POSITION_STRATUM_NAMES,
    POSITION_STRATUM_ROWS_PER_GROUP,
    PROTOCOL_PATH,
    REFUSAL_SCHEMA_VERSION,
    RESERVED_RUN_ID,
    TAP_IDS,
    VALIDATION_SCHEMA_VERSION,
    VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES,
    VECTOR_STATUS_MEASURED,
    VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT,
    VISIT_VECTORS_SCHEMA_VERSION,
    load_inkling2_module_tap_package_v4,
    main,
    run_capture_v4,
    validate_capture_package_v4,
    validate_capture_protocol_v4,
)
from neural_geometry.inkling2_ofs_event_stream import OfsJetStreamTapPublisher


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_FILE = ROOT / PROTOCOL_PATH
PROMPT_TEXT_SUBSTRING = "The laboratory keeps a quiet record"
HIDDEN_SIZE = 4
PROMPT_SET_IDS = (
    "long_context_compass_cycle_v0",
    "long_context_compass_cycle_shuffled_labels_v0",
)
FULL_ATTENTION_LAYER_IDS = (5, 11, 17, 23)
_ACTIVATION_TEMPLATE = np.zeros(1152, dtype=np.float32)
_ACTIVATION_TEMPLATE[:8] = np.linspace(0.1, 1.0, 8, dtype=np.float32)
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
    shape = np.asarray(gate).shape
    if len(shape) < 1 or shape[-1] != 1152:
        raise ValueError("fake _softcapped_swiglu width drifted")
    return np.broadcast_to(_ACTIVATION_TEMPLATE, shape)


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
        total_rows = token_count * 8
        gate_placeholder = np.broadcast_to(
            np.zeros((1, 1152), dtype=np.float32), (total_rows, 1152)
        )
        activation = _softcapped_swiglu(
            gate_placeholder, gate_placeholder, 4.0, 25.0, None
        )
        weights = np.stack(
            [_route_weights(self.layer_index, t) for t in range(token_count)]
        ).reshape(1, token_count, 8)
        z = np.ones((8, 1, observer.HIDDEN_SIZE), dtype=np.float32)
        rows = np.zeros(total_rows, dtype=np.int64)
        rows[-8:] = np.arange(8, dtype=np.int64)
        if self.sorted_rows:
            return z, weights, rows
        return z, weights, None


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
            (batch, 24, 1, 128), 0.01 * (self.layer_index + 1), dtype=np.float32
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
        out = np.empty((1, 24, length, 128), dtype=np.float32)
        positions = np.arange(length, dtype=np.float64)
        if self.layer_index in FULL_ATTENTION_LAYER_IDS:
            n_visible = positions + 1.0
        else:
            n_visible = np.minimum(positions + 1.0, 1024.0)
        for h in range(24):
            kv = h // 3
            sink = _sink_value(self.layer_index, h)
            p_key_sum = n_visible / (math.exp(sink) + n_visible)
            out[0, h, :, :] = (
                p_key_sum[:, None].astype(np.float32)
                * _v_constant(self.layer_index, kv)[None, :]
            )
        if self.corrupt_attention_output:
            out = out * np.float32(2.0)
        if self.nondeterministic:
            _NONDETERMINISTIC_CALL_COUNT[0] += 1
            out = out * np.float32(1.0 + 0.001 * _NONDETERMINISTIC_CALL_COUNT[0])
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
    ) -> None:
        self.degenerate_visit0 = degenerate_visit0
        self.calls = 0
        self.layers = [
            _FakeLayer(
                index,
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
        authorize_inkling2_module_tap_capture_one_shot_v4=authorized,
        ofs_environment_id="local",
        ofs_tenant_id="default",
        nats_url=None,
    )


def _run_fake_capture(
    tmp_path: Path,
    *,
    degenerate_visit0: bool = False,
    corrupt_attention_output: bool = False,
    nondeterministic: bool = False,
    progress=None,
):
    args = _make_args(tmp_path)
    fake_model = _FakeInklingModel(
        degenerate_visit0=degenerate_visit0,
        corrupt_attention_output=corrupt_attention_output,
        nondeterministic=nondeterministic,
    )
    delivered: list[dict] = []

    def transport(event: dict) -> dict:
        delivered.append(event)
        return {"seq": len(delivered)}

    publisher = OfsJetStreamTapPublisher(
        environment_id="local",
        tenant_id="default",
        expected_event_count=OFS_EXPECTED_EVENT_COUNT,
        transport=transport,
        max_queue_size=64,
        backpressure_timeout_seconds=5.0,
        retry_backoff_seconds=(0.0, 0.0, 0.0),
    )
    validation = run_capture_v4(
        args,
        model_loader=lambda _: (fake_model, _fake_processor),
        state_converter=lambda state: state,
        input_converter=lambda array: array,
        model_directory_validator=_fake_directory_validator,
        progress=progress,
        event_publisher=publisher,
    )
    return args, validation, publisher, delivered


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


def test_protocol_v4_validates_with_no_authority():
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    report = validate_capture_protocol_v4(protocol, repo_root=ROOT)
    assert report["valid"] is True
    assert report["protocol_id"] == "neural_geometry_inkling2_module_tap_capture_protocol_v4"
    assert report["authorization_flag"] == AUTHORIZATION_FLAG
    assert report["reserved_run_id"] == RESERVED_RUN_ID
    assert report["observer_frame_id"] == OBSERVER_FRAME_ID
    assert report["tap_ids"] == list(TAP_IDS)
    assert report["state_tap_visit_count_per_group"] == 145
    assert report["aggregate_tap_visit_count_per_group"] == 288
    assert report["tap_visit_count_per_group"] == 433
    assert report["position_stratum_count"] == 11
    assert report["position_stratum_rows_per_group"] == 528
    assert report["attention_row_probe_observations_per_group"] == 144
    assert report["ofs_expected_event_count"] == 768
    assert report["execution_authorized"] is False
    assert report["authorization_consumed"] is False
    bad = copy.deepcopy(protocol)
    bad["reserved_run_id"] = "tampered"
    with pytest.raises(ValueError, match="protocol_field_mismatch:reserved_run_id"):
        validate_capture_protocol_v4(bad, repo_root=ROOT)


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


def test_run_capture_v4_requires_authorization_flag(tmp_path):
    args = _make_args(tmp_path, authorized=False)
    with pytest.raises(RuntimeError, match="refusing to run"):
        run_capture_v4(args)


@pytest.fixture(scope="module")
def valid_capture(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("valid_capture")
    progress = []
    args, validation, publisher, delivered = _run_fake_capture(
        tmp_path, progress=progress.append
    )
    return args, validation, publisher, delivered, progress


def test_end_to_end_fake_position_stratified_capture(valid_capture):
    args, validation, publisher, delivered, progress = valid_capture
    assert validation["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert validation["valid"] is True
    assert validation["capture_executed"] is True
    assert validation["group_count"] == 2
    assert validation["visit_state_count"] == 49
    assert validation["prompt_count"] == 16
    assert validation["min_prompt_token_count"] > 1024
    assert validation["all_prompts_exceed_sliding_window"] is True
    assert validation["observer_frame_id"] == OBSERVER_FRAME_ID
    assert validation["tap_ids"] == list(TAP_IDS)
    assert validation["tap_visit_count_per_group"] == 433
    assert validation["state_tap_visit_count_per_group"] == 145
    assert validation["aggregate_tap_visit_count_per_group"] == 288
    assert validation["measured_vector_count"] == 2 * 145
    assert validation["abstained_vector_count"] == 0
    assert validation["not_applicable_count"] == 4
    assert validation["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 2 * 145,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 4,
    }
    assert validation["routing_observation_count"] == 768
    assert validation["aggregate_observation_count"] == 2 * 288
    assert validation["attention_head_observation_count"] == 2304
    assert validation["attention_row_measured_head_observation_count"] == 2304
    assert validation["attention_row_abstained_head_observation_count"] == 0
    assert validation["expert_contribution_observation_count"] == 12288
    assert validation["mlp_neuron_visit_count"] == 96
    assert validation["mlp_neuron_expert_observation_count"] == 12288
    assert validation["position_stratum_observation_count"] == 2 * 528
    assert validation["attention_row_probe_observation_count"] == 2 * 144
    assert validation["attention_row_probe_measured_head_observation_count"] == 2 * 48 * 3 * 24
    assert validation["attention_row_probe_abstained_head_observation_count"] == 0
    assert validation["ofs_stream_expected_event_count"] == 768
    assert validation["ofs_stream_acked_count"] == 768
    assert len(validation["ofs_stream_event_chain_sha256"]) == 64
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
        assert event["aggregate_observation_count"] == 288
        assert PROMPT_TEXT_SUBSTRING not in json.dumps(event)

    receipt = publisher.receipt()
    assert receipt["complete"] is True
    assert receipt["acked_count"] == 768
    assert receipt["failed_count"] == 0
    assert receipt["stream_name"] == "OFS_LOCAL_DEFAULT"
    assert receipt["subject"] == "ofs.local.default.events.inkling2_tap_visit_aggregate"
    assert receipt["backpressure_policy"] == "ABORT_CAPTURE_FAIL_CLOSED"
    assert receipt["backpressure_timeout_seconds"] == 5.0
    assert receipt["max_queue_size"] == 64
    assert receipt["event_type"] == OFS_EVENT_TYPE
    assert len(delivered) == 768
    assert [event["sequence"]["index"] for event in delivered] == list(range(1, 769))
    assert all(event["sequence"]["total"] == 768 for event in delivered)
    assert all(event["payload"]["kind"] == OFS_EVENT_TYPE for event in delivered)
    assert delivered[0]["previousEventId"] is None
    assert delivered[767]["previousEventId"] == delivered[766]["eventId"]
    assert delivered[0]["group"]["groupId"] == "long_context_compass_cycle_v0"
    assert delivered[767]["group"]["groupId"] == "long_context_compass_cycle_shuffled_labels_v0"
    assert delivered[767]["visit"]["visitIndex"] == 47
    assert all(
        set(event["payload"])
        == {
            "kind",
            "attentionHeads",
            "expertContribution",
            "attentionRows",
            "mlpNeurons",
            "positionStrata",
        }
        for event in delivered
    )
    assert PROMPT_TEXT_SUBSTRING not in json.dumps(delivered)

    assert args.output_dir.is_dir()
    assert args.attempt_receipt.is_file()
    assert not args.failure_receipt.exists()
    assert {path.name for path in args.output_dir.iterdir()} == set(PACKAGE_ROLES.values())

    rows = _read_vector_rows(args.output_dir)
    assert len(rows) == 2
    for row in rows:
        assert row["schema_version"] == VISIT_VECTORS_SCHEMA_VERSION
        assert row["position_stratum_observation_count"] == 528
        assert row["attention_row_probe_observation_count"] == 144
        assert row["attention_row_probe_measured_head_observation_count"] == 48 * 3 * 24
        assert row["attention_row_probe_abstained_head_observation_count"] == 0
        assert row["aggregate_observation_count"] == 288
        strata_payload = row["position_strata"]
        assert strata_payload["schema_version"] == "sno.inkling2_position_strata_summary.v1"
        assert strata_payload["stratum_names"] == list(POSITION_STRATUM_NAMES)
        assert strata_payload["stratum_count"] == 11
        assert len(strata_payload["per_visit"]) == 48
        for visit in range(48):
            visit_payload = strata_payload["per_visit"][str(visit)]
            assert len(visit_payload["strata"]) == POSITION_STRATUM_COUNT
            for name in POSITION_STRATUM_NAMES:
                stratum = visit_payload["strata"][name]
                assert stratum["position_count_total"] > 0
                assert sum(stratum["selection_counts"]) == (
                    8 * stratum["position_count_total"]
                )
                assert len(stratum["head_contribution_shares"]) == 24
                assert sum(stratum["head_contribution_shares"]) == pytest.approx(1.0)
                if name in ("early_label_prefix", "window_boundary", "final_token"):
                    assert stratum["attention_probe"] is True
                    assert stratum["attention_row_measured_head_count"] == 24
                    assert stratum["attention_row_abstained_head_indices"] == []
                    assert stratum["attention_row_measured_prompt_head_count"] == 8 * 24
                else:
                    assert stratum["attention_probe"] is False
                    assert stratum["attention_row_measured_head_count"] == 0
                    assert stratum["attention_row_abstained_head_indices"] == []
                    assert stratum["attention_row_equivalence_max_absolute_difference"] is None
        final_stratum = strata_payload["per_visit"]["0"]["strata"]["final_token"]
        assert final_stratum["position_count_total"] == 8
        assert sum(final_stratum["selection_counts"]) == 64
        assert len(final_stratum["top_heads"]) == 5
        assert all(
            final_stratum["top_heads"][index]["gated_output_norm_mean"]
            >= final_stratum["top_heads"][index + 1]["gated_output_norm_mean"]
            for index in range(4)
        )

    replayed = validate_capture_package_v4(
        package_dir=args.output_dir,
        protocol_path=PROTOCOL_FILE,
        repo_root=ROOT,
    )
    assert replayed["valid"] is True
    assert replayed["package_id"] == validation["package_id"]
    assert replayed["ofs_stream_acked_count"] == 768
    assert replayed["ofs_stream_event_chain_sha256"] == validation["ofs_stream_event_chain_sha256"]

    ingested = load_inkling2_module_tap_package_v4(
        args.output_dir, repo_root=ROOT, protocol_path=PROTOCOL_FILE
    )
    assert ingested["schema_version"] == INGESTION_SCHEMA_VERSION
    assert ingested["valid"] is True
    assert set(ingested["payloads"]) == {"plan", "rows", "summary", "manifest"}
    assert len(ingested["payloads"]["rows"]) == 2


def test_end_to_end_fake_capture_abstains_on_degenerate_visit_zero(tmp_path):
    args, validation, _publisher, _delivered = _run_fake_capture(
        tmp_path, degenerate_visit0=True
    )
    assert validation["valid"] is True
    assert validation["measured_vector_count"] == 2 * 142
    assert validation["abstained_vector_count"] == 2 * 3
    assert validation["not_applicable_count"] == 4
    assert validation["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 2 * 142,
        VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES: 2 * 3,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 4,
    }
    rows = _read_vector_rows(args.output_dir)
    for row in rows:
        for tap in ("visit_entry", "post_attention", "post_mlp"):
            assert (
                row["taps"][tap]["vector_status"]["0"]
                == VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
            )
        assert len(row["position_strata"]["per_visit"]) == 48


def test_attention_row_equivalence_failure_abstains_probe_heads(tmp_path):
    args, validation, _publisher, _delivered = _run_fake_capture(
        tmp_path, corrupt_attention_output=True
    )
    assert validation["valid"] is True
    assert validation["attention_row_measured_head_observation_count"] == 0
    assert validation["attention_row_abstained_head_observation_count"] == 2304
    assert validation["attention_row_probe_measured_head_observation_count"] == 0
    assert validation["attention_row_probe_abstained_head_observation_count"] == 2 * 48 * 3 * 24
    rows = _read_vector_rows(args.output_dir)
    for row in rows:
        for visit in range(48):
            for name in ("early_label_prefix", "window_boundary", "final_token"):
                stratum = row["position_strata"]["per_visit"][str(visit)]["strata"][name]
                assert stratum["attention_row_measured_head_count"] == 0
                assert stratum["attention_row_abstained_head_indices"] == list(range(24))
                assert stratum["attention_row_measured_prompt_head_count"] == 0
                assert stratum["attention_row_abstained_prompt_head_count"] == 8 * 24


def test_position_stratified_v4_package_tamper_rejected(tmp_path, valid_capture):
    args = valid_capture[0]
    valid_package = args.output_dir

    # Without manifest refresh: artifact binding must fail.
    altered = tmp_path / "altered"
    shutil.copytree(valid_package, altered)
    rows = _read_vector_rows(altered)
    rows[0]["position_strata"]["per_visit"]["0"]["strata"]["bin_0"][
        "selection_counts"
    ][0] += 1
    _write_vector_rows(altered, rows)
    with pytest.raises(ValueError, match="artifact binding failed"):
        validate_capture_package_v4(
            package_dir=altered, protocol_path=PROTOCOL_FILE, repo_root=ROOT
        )

    # Selection count total drift with refreshed manifest.
    counts_tamper = tmp_path / "counts-tamper"
    shutil.copytree(valid_package, counts_tamper)
    rows = _read_vector_rows(counts_tamper)
    rows[0]["position_strata"]["per_visit"]["0"]["strata"]["bin_0"][
        "selection_counts"
    ][0] += 1
    _write_vector_rows(counts_tamper, rows)
    _refresh_manifest_artifacts(counts_tamper)
    with pytest.raises(ValueError, match="selection_counts drifted"):
        validate_capture_package_v4(
            package_dir=counts_tamper, protocol_path=PROTOCOL_FILE, repo_root=ROOT
        )

    # Head share drift (does not sum to one).
    share_tamper = tmp_path / "share-tamper"
    shutil.copytree(valid_package, share_tamper)
    rows = _read_vector_rows(share_tamper)
    rows[0]["position_strata"]["per_visit"]["0"]["strata"]["bin_0"][
        "head_contribution_shares"
    ][0] += 0.5
    _write_vector_rows(share_tamper, rows)
    _refresh_manifest_artifacts(share_tamper)
    with pytest.raises(ValueError, match="do not sum to one"):
        validate_capture_package_v4(
            package_dir=share_tamper, protocol_path=PROTOCOL_FILE, repo_root=ROOT
        )

    # Stream receipt drift in manifest.
    receipt_tamper = tmp_path / "receipt-tamper"
    shutil.copytree(valid_package, receipt_tamper)
    manifest_path = receipt_tamper / PACKAGE_ROLES["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["ofs_stream_receipt"]["event_chain_sha256"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="extension drifted"):
        validate_capture_package_v4(
            package_dir=receipt_tamper, protocol_path=PROTOCOL_FILE, repo_root=ROOT
        )


def test_failure_receipt_preserved_on_loader_error(tmp_path):
    args = _make_args(tmp_path)

    def failing_loader(_):
        raise RuntimeError("boom loader")

    with pytest.raises(RuntimeError, match="boom loader"):
        run_capture_v4(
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


def test_determinism_failure_on_position_strata_aborts(tmp_path):
    args = _make_args(tmp_path)
    fake_model = _FakeInklingModel(nondeterministic=True)
    with pytest.raises(ValueError, match="determinism"):
        run_capture_v4(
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
    assert payload["position_stratum_count"] == 11
    assert payload["ofs_expected_event_count"] == 768


def test_validate_package_cli_prints_report(capsys, valid_capture):
    args = valid_capture[0]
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
    assert payload["position_stratum_observation_count"] == 2 * POSITION_STRATUM_ROWS_PER_GROUP
    assert payload["attention_row_probe_observation_count"] == 2 * ATTENTION_ROW_PROBE_OBSERVATIONS_PER_GROUP


def test_capture_v4_module_imports_no_mlx_or_omlx():
    code = (
        "import sys; "
        "import neural_geometry.inkling2_module_tap_capture_v4; "
        "assert 'mlx' not in sys.modules; "
        "assert 'omlx' not in sys.modules; "
        "assert 'nats' not in sys.modules"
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
