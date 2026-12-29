from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_geometry import inkling2_observer as observer
from neural_geometry.inkling2_experiment_runner import (
    canonical_json_sha256,
    sha256_file,
)
from neural_geometry.inkling2_module_tap_capture_v2 import (
    ARTIFACT_ROLES,
    ATTEMPT_SCHEMA_VERSION,
    AUTHORIZATION_FLAG,
    FAILURE_SCHEMA_VERSION,
    INGESTION_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    PACKAGE_ROLES,
    PLAN_SCHEMA_VERSION,
    PROTOCOL_CANONICAL_SHA256,
    PROTOCOL_PATH,
    PROTOCOL_VALIDATION_SCHEMA_VERSION,
    REFUSAL_SCHEMA_VERSION,
    RESERVED_RUN_ID,
    ROUTING_NUM_EXPERTS,
    ROUTING_SCHEMA_VERSION,
    ROUTING_TOP_K,
    SUMMARY_SCHEMA_VERSION,
    TAP_IDS,
    TAP_VISIT_COUNT_PER_GROUP,
    VALIDATION_SCHEMA_VERSION,
    VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES,
    VECTOR_STATUS_MEASURED,
    VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT,
    VISIT_INDICES_BY_TAP,
    VISIT_VECTORS_SCHEMA_VERSION,
    load_inkling2_module_tap_package_v2,
    main,
    run_capture_v2,
    validate_capture_package_v2,
    validate_capture_protocol_v2,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_FILE = ROOT / PROTOCOL_PATH
PROMPT_TEXT_SUBSTRING = "The laboratory keeps a quiet record"
HIDDEN_SIZE = 4
PROMPT_SET_IDS = (
    "long_context_compass_cycle_v0",
    "long_context_compass_cycle_shuffled_labels_v0",
)


def _load_cycle_metadata() -> dict[str, tuple[int, int]]:
    metadata: dict[str, tuple[int, int]] = {}
    for position, prompt_set_id in enumerate(PROMPT_SET_IDS):
        payload = json.loads(
            (
                ROOT / "protocols" / "prompt_sets" / f"{prompt_set_id}.json"
            ).read_text(encoding="utf-8")
        )
        for item in payload["prompts"]:
            metadata[str(item["text"])] = (
                int(item["cycle_index"]),
                position,
            )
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
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(_frozen_config()), encoding="utf-8"
    )
    return model_dir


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
            raise AssertionError("FakeMLP.unreduced must be called sorted_rows=True")
        self.calls += 1
        arr = np.asarray(x, dtype=np.float64)
        route_input = arr[:, -1, :] if arr.ndim == 3 else arr
        self.route(route_input, x32)
        return x * 0.5, x32 * 0.5, None


class _AlternatingMLP(_FakeMLP):
    counter = 0

    def route(self, x, x32=None):
        _AlternatingMLP.counter += 1
        indices, weights = super().route(x, x32)
        return indices, weights + 0.001 * float(_AlternatingMLP.counter)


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


class _FakeInklingModel:
    """Deterministic fake with 24 layers and optional visit-0 degeneracy."""

    def __init__(
        self,
        *,
        degenerate_visit0: bool = False,
        alternating_routing: bool = False,
    ) -> None:
        self.degenerate_visit0 = degenerate_visit0
        self.calls = 0
        self.layers = [_FakeLayer(index) for index in range(24)]
        if alternating_routing:
            for layer in self.layers:
                layer.mlp = _AlternatingMLP(layer.layer_index)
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
        if self.degenerate_visit0:
            h = np.ones_like(prompt_signal)
        else:
            h = prompt_signal
        blocks = []
        for visit_index, (layer_index, _pass_index) in enumerate(
            self.schedule
        ):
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
        authorize_inkling2_module_tap_capture_one_shot_v2=authorized,
    )


def _run_fake_capture(
    tmp_path: Path,
    *,
    degenerate_visit0: bool = False,
    alternating_routing: bool = False,
    progress=None,
) -> tuple[argparse.Namespace, dict, _FakeInklingModel]:
    args = _make_args(tmp_path)
    fake_model = _FakeInklingModel(
        degenerate_visit0=degenerate_visit0,
        alternating_routing=alternating_routing,
    )
    validation = run_capture_v2(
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


def test_protocol_v2_validates_with_no_authority() -> None:
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    report = validate_capture_protocol_v2(protocol, repo_root=ROOT)
    assert report == {
        "schema_version": PROTOCOL_VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "errors": [],
        "protocol_id": "neural_geometry_inkling2_module_tap_capture_protocol_v2",
        "canonical_sha256": PROTOCOL_CANONICAL_SHA256,
        "authorization_flag": AUTHORIZATION_FLAG,
        "reserved_run_id": RESERVED_RUN_ID,
        "tap_ids": list(TAP_IDS),
        "visit_state_count": 49,
        "tap_visit_count_per_group": 193,
        "prompt_count": 16,
        "prompt_set_count": 2,
        "sliding_window_size": 1024,
        "execution_authorized": False,
        "authorization_consumed": False,
    }
    assert report["canonical_sha256"] == (
        "6a5d5898097a08be8188ebdff6f9b8de1df1a9da84912ba71ec4debb7285333b"
    )

    tamper_cases: list[dict] = []

    tampered_flag = copy.deepcopy(protocol)
    tampered_flag["authorization_flag"] = (
        "--authorize-inkling2-module-tap-capture-one-shot"
    )
    tamper_cases.append(tampered_flag)

    tampered_authorization = copy.deepcopy(protocol)
    tampered_authorization["authorization"]["execution_authorized"] = True
    tamper_cases.append(tampered_authorization)

    tampered_supersedes = copy.deepcopy(protocol)
    tampered_supersedes["supersedes_protocol"]["reopens_consumed_split"] = True
    tamper_cases.append(tampered_supersedes)

    tampered_family_tokens = copy.deepcopy(protocol)
    tampered_family_tokens["prompt_family_binding"][
        "total_active_token_count"
    ] = 12345
    tamper_cases.append(tampered_family_tokens)

    tampered_family_counts = copy.deepcopy(protocol)
    tampered_family_counts["prompt_family_binding"][
        "min_observed_inkling_token_count"
    ] = 1000
    tamper_cases.append(tampered_family_counts)

    tampered_overlay_sha = copy.deepcopy(protocol)
    tampered_overlay_sha["tap_protocol"]["runtime_overlay"][
        "omlx_patch_file_sha256"
    ]["model.py"] = "0" * 64
    tamper_cases.append(tampered_overlay_sha)

    tampered_content = copy.deepcopy(protocol)
    tampered_content["claim_boundary"] = "tampered"
    tamper_cases.append(tampered_content)

    tampered_package = copy.deepcopy(protocol)
    tampered_package["package_contract"]["tap_visit_count_per_group"] = 145
    tamper_cases.append(tampered_package)

    for tampered in tamper_cases:
        with pytest.raises(
            ValueError,
            match="Inkling2 module-tap capture protocol validation failed",
        ):
            validate_capture_protocol_v2(tampered, repo_root=ROOT)


def test_authorization_flag_is_checked_before_paths_and_model_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_root = tmp_path / "repo-root"
    exit_code = main(
        [
            "--repo-root",
            str(repo_root),
            "--protocol",
            "/nonexistent/protocol.json",
            "--model-dir",
            "/nonexistent/model",
            "--output-dir",
            "/nonexistent/output",
            "--attempt-receipt",
            "/nonexistent/attempt.json",
            "--failure-receipt",
            "/nonexistent/failure.json",
        ]
    )
    assert exit_code == 1
    refusal = json.loads(capsys.readouterr().out)
    assert refusal == {
        "schema_version": REFUSAL_SCHEMA_VERSION,
        "authorized": False,
        "refusal": "missing_authorization_flag",
        "authorization_flag": AUTHORIZATION_FLAG,
        "model_access_performed": False,
        "live_session_opened": False,
        "capture_execution_authorized": False,
        "message": (
            "refusing to run the Inkling-2-Mini module-tap capture without "
            + AUTHORIZATION_FLAG
        ),
    }
    assert not repo_root.exists()

    args = _make_args(tmp_path, authorized=False)
    calls: list[str] = []

    def loader(_: Path):
        calls.append("loader")
        raise AssertionError(
            "model loader must not be called without authorization"
        )

    with pytest.raises(RuntimeError, match=AUTHORIZATION_FLAG):
        run_capture_v2(args, model_loader=loader)
    assert calls == []
    assert not args.output_dir.exists()
    assert not args.attempt_receipt.exists()
    assert not args.failure_receipt.exists()


def test_end_to_end_fake_module_tap_routing_capture(tmp_path: Path) -> None:
    progress: list[dict] = []
    args, validation, _model = _run_fake_capture(
        tmp_path, progress=progress.append
    )
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))

    rows = _read_vector_rows(args.output_dir)
    assert len(rows) == 2
    expected_active_tokens = sum(
        sum(row["prompt_token_counts"]) for row in rows
    )
    expected_min = min(
        value for row in rows for value in row["prompt_token_counts"]
    )
    expected_max = max(
        value for row in rows for value in row["prompt_token_counts"]
    )
    assert expected_min > 1024
    assert expected_max >= expected_min
    assert expected_active_tokens == sum(
        row["active_token_count"] for row in rows
    )

    assert validation["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert validation["valid"] is True
    assert validation["capture_executed"] is True
    assert validation["group_count"] == 2
    assert validation["visit_state_count"] == 49
    assert validation["prompt_count"] == 16
    assert validation["active_token_count"] == expected_active_tokens
    assert validation["min_prompt_token_count"] == expected_min
    assert validation["max_prompt_token_count"] == expected_max
    assert validation["sliding_window_size"] == 1024
    assert validation["all_prompts_exceed_sliding_window"] is True
    assert validation["tap_ids"] == list(TAP_IDS)
    assert validation["tap_visit_count_per_group"] == TAP_VISIT_COUNT_PER_GROUP
    assert validation["measured_vector_count"] == 2 * 145
    assert validation["abstained_vector_count"] == 0
    assert validation["not_applicable_count"] == 2 * 2
    assert validation["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 2 * 145,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 2 * 2,
    }
    assert validation["routing_visit_count_per_group"] == 48
    assert validation["routing_observation_count"] == 2 * 8 * 48 == 768
    assert validation["authorization_consumed"] is True
    assert validation["replication_opened"] is False
    assert validation["scientific_claim_ready"] is False
    assert validation["capture_complete"] is True

    assert len(progress) == 2
    for index, event in enumerate(progress):
        assert event["phase"] == "group"
        assert event["index"] == index + 1
        assert event["measured_vector_count"] == 145
        assert event["abstained_vector_count"] == 0
        assert event["not_applicable_count"] == 2
        assert event["active_tokens"] > 0
        assert event["visit0_status"] == VECTOR_STATUS_MEASURED
        assert isinstance(event["visit48_vector"], list)
        assert len(event["visit48_vector"]) == 4
        assert event["routing_observations"] == 8 * 48
        assert PROMPT_TEXT_SUBSTRING not in json.dumps(event)

    assert args.output_dir.is_dir()
    assert args.attempt_receipt.is_file()
    assert not args.failure_receipt.exists()
    assert {path.name for path in args.output_dir.iterdir()} == set(
        PACKAGE_ROLES.values()
    )
    attempt = json.loads(args.attempt_receipt.read_text(encoding="utf-8"))
    assert attempt["schema_version"] == ATTEMPT_SCHEMA_VERSION
    assert attempt["authorization_consumed"] is True

    plan = json.loads(
        (args.output_dir / PACKAGE_ROLES["plan"]).read_text(encoding="utf-8")
    )
    assert plan["schema_version"] == PLAN_SCHEMA_VERSION
    assert plan["model_id"] == observer.MODEL_ID
    assert plan["prompt_family_binding"] == protocol["prompt_family_binding"]
    assert plan["tap_ids"] == list(TAP_IDS)
    assert plan["capture_visits"] == list(range(49))
    assert plan["visit_state_count"] == 49
    assert plan["determinism_check"] == {
        "checked": True,
        "tap_ids": list(TAP_IDS),
        "tap_visit_count": 193,
        "max_absolute_difference": 0.0,
        "routing_identical": True,
        "passed": True,
    }
    assert plan["timings"]["prompt_count"] == 16
    assert plan["timings"]["active_token_count"] == expected_active_tokens
    assert plan["timings"]["measured_vector_count"] == 2 * 145
    assert plan["timings"]["abstained_vector_count"] == 0
    assert plan["timings"]["not_applicable_count"] == 4
    assert plan["timings"]["routing_observation_count"] == 768
    assert plan["raw_payloads_persisted"] is False
    assert plan["prompt_text_persisted"] is False
    assert plan["hidden_states_persisted"] is False
    assert plan["logits_persisted"] is False

    summary = json.loads(
        (args.output_dir / PACKAGE_ROLES["summary"]).read_text(
            encoding="utf-8"
        )
    )
    assert summary["schema_version"] == SUMMARY_SCHEMA_VERSION
    assert summary["package_id"] == validation["package_id"]
    assert summary["one_shot_run_id"] == RESERVED_RUN_ID
    assert summary["model_id"] == observer.MODEL_ID
    assert summary["group_count"] == 2
    assert summary["visit_state_count"] == 49
    assert summary["prompt_count"] == 16
    assert summary["active_token_count"] == expected_active_tokens
    assert summary["min_prompt_token_count"] == expected_min
    assert summary["max_prompt_token_count"] == expected_max
    assert summary["sliding_window_size"] == 1024
    assert summary["all_prompts_exceed_sliding_window"] is True
    assert summary["tap_ids"] == list(TAP_IDS)
    assert summary["tap_visit_count_per_group"] == 193
    assert summary["measured_vector_count"] == 2 * 145
    assert summary["abstained_vector_count"] == 0
    assert summary["not_applicable_count"] == 4
    assert summary["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 2 * 145,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 4,
    }
    assert summary["routing_visit_count_per_group"] == 48
    assert summary["routing_observation_count"] == 768
    assert summary["capture_complete"] is True
    assert summary["authorization_consumed"] is True
    assert summary["replication_opened"] is False
    assert summary["retry_under_same_protocol_authorized"] is False
    assert summary["analysis_performed"] is False
    assert summary["atlas_admission_established"] is False
    assert summary["scientific_claim_ready"] is False
    assert summary["evidence_stage"] == "E1"
    assert summary["claim_classification"] == (
        "long_context_module_tap_and_routing_capture_metadata_only_"
        "no_scientific_claim"
    )

    manifest = json.loads(
        (args.output_dir / PACKAGE_ROLES["manifest"]).read_text(
            encoding="utf-8"
        )
    )
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["package_id"] == validation["package_id"]
    assert manifest["one_shot_run_id"] == RESERVED_RUN_ID
    assert manifest["protocol_id"] == (
        "neural_geometry_inkling2_module_tap_capture_protocol_v2"
    )
    assert manifest["protocol_canonical_sha256"] == PROTOCOL_CANONICAL_SHA256
    assert manifest["record_count"] == 2
    assert manifest["visit_state_count"] == 49
    assert manifest["tap_ids"] == list(TAP_IDS)
    assert manifest["tap_visit_count_per_group"] == 193
    assert manifest["measured_vector_count"] == 2 * 145
    assert manifest["abstained_vector_count"] == 0
    assert manifest["not_applicable_count"] == 4
    assert manifest["complete"] is True
    assert manifest["atomic_publish"] is True
    assert manifest["manifest_written_last"] is True
    assert manifest["authorization_consumed"] is True
    assert manifest["replication_opened"] is False
    assert manifest["retry_under_same_protocol_authorized"] is False
    assert manifest["raw_payloads_persisted"] is False
    assert manifest["claims_not_supported"] == protocol["claims_not_supported"]

    expected_keys = {str(visit) for visit in range(49)}
    schedule = observer.build_visit_schedule()
    group_ids: set[str] = set()
    negative_controls = 0
    for row in rows:
        assert row["schema_version"] == VISIT_VECTORS_SCHEMA_VERSION
        assert row["group_id"] not in group_ids
        group_ids.add(row["group_id"])
        assert row["prompt_set_id"] == row["group_id"]
        assert row["family_component_id"] == row["group_id"]
        assert row["role"] in (
            "long_context_positive",
            "long_context_shuffled_labels_control",
        )
        if row["is_negative_control"]:
            negative_controls += 1
            assert row["role"] == "long_context_shuffled_labels_control"
        else:
            assert row["role"] == "long_context_positive"
        assert "prompt_text_sha256s" not in row
        assert "prompt_texts" not in row
        assert row["prompt_count"] == 8
        assert row["unit_count"] == 8
        assert len(row["prompt_token_counts"]) == 8
        assert all(value > 1024 for value in row["prompt_token_counts"])
        assert row["active_token_count"] == sum(row["prompt_token_counts"])
        assert row["min_prompt_token_count"] == min(row["prompt_token_counts"])
        assert row["max_prompt_token_count"] == max(row["prompt_token_counts"])
        assert row["pair_count"] == 28
        assert row["measured_vector_count"] == 145
        assert row["abstained_vector_count"] == 0
        assert row["not_applicable_count"] == 2
        assert set(row["taps"]) == set(
            ("visit_entry", "post_attention", "post_mlp")
        )
        for tap in ("visit_entry", "post_attention", "post_mlp"):
            tap_payload = row["taps"][tap]
            assert tap_payload["observed_visit_indices"] == list(range(49))
            assert set(tap_payload["vectors"]) == expected_keys
            assert set(tap_payload["vector_status"]) == expected_keys
            assert set(tap_payload["scale_fit"]) == expected_keys
            for visit in VISIT_INDICES_BY_TAP[tap]:
                key = str(visit)
                assert tap_payload["vector_status"][key] == (
                    VECTOR_STATUS_MEASURED
                )
                vector = tap_payload["vectors"][key]
                assert isinstance(vector, list) and len(vector) == 4
                assert all(math.isfinite(value) for value in vector)
                scale = tap_payload["scale_fit"][key]
                assert math.isfinite(scale) and scale > 0.0
        for tap in ("post_attention", "post_mlp"):
            assert row["taps"][tap]["vector_status"]["48"] == (
                VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT
            )
            assert row["taps"][tap]["vectors"]["48"] is None
            assert row["taps"][tap]["scale_fit"]["48"] is None
            assert row["taps"][tap]["measured_count"] == 48
            assert row["taps"][tap]["abstained_count"] == 0
            assert row["taps"][tap]["not_applicable_count"] == 1
        assert row["taps"]["visit_entry"]["measured_count"] == 49
        assert row["taps"]["visit_entry"]["not_applicable_count"] == 0

        routing = row["moe_routing"]
        assert routing["schema_version"] == ROUTING_SCHEMA_VERSION
        assert routing["observed_visit_indices"] == list(range(48))
        assert routing["top_k"] == 8
        assert routing["num_experts"] == 128
        assert set(routing["per_visit"]) == {
            str(visit) for visit in range(48)
        }
        for visit in range(48):
            entry = routing["per_visit"][str(visit)]
            assert entry["visit_index"] == visit
            assert entry["layer_index"] == schedule[visit][0]
            assert entry["loop_pass"] == schedule[visit][1]
            assert entry["prompt_count"] == 8
            assert len(entry["selection_counts"]) == 128
            assert all(
                isinstance(count, int) and 0 <= count <= 8
                for count in entry["selection_counts"]
            )
            assert sum(entry["selection_counts"]) == 8 * 8
            assert len(entry["selection_share"]) == 128
            assert all(
                math.isclose(
                    entry["selection_share"][expert],
                    entry["selection_counts"][expert] / 8.0,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                for expert in range(128)
            )
            assert len(entry["mean_router_weight"]) == 128
            assert all(
                math.isfinite(weight) and weight >= 0.0
                for weight in entry["mean_router_weight"]
            )
            assert entry["unique_expert_count"] == sum(
                1 for count in entry["selection_counts"] if count > 0
            )
            assert math.isclose(
                entry["max_expert_selection_share"],
                max(entry["selection_share"]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            assert math.isfinite(entry["mean_top8_weight_entropy"])
            assert entry["mean_top8_weight_entropy"] >= 0.0
    assert group_ids == set(PROMPT_SET_IDS)
    assert negative_controls == 1

    all_text = "".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in args.output_dir.iterdir()
        if path.is_file()
    )
    assert PROMPT_TEXT_SUBSTRING not in all_text
    assert "prompt_text_sha256s" not in all_text

    replayed = validate_capture_package_v2(
        package_dir=args.output_dir,
        protocol_path=PROTOCOL_FILE,
        repo_root=ROOT,
    )
    assert replayed["valid"] is True
    assert replayed["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert replayed["package_id"] == validation["package_id"]
    assert replayed["group_count"] == 2
    assert replayed["prompt_count"] == 16
    assert replayed["measured_vector_count"] == 290
    assert replayed["abstained_vector_count"] == 0
    assert replayed["not_applicable_count"] == 4
    assert replayed["routing_observation_count"] == 768

    ingested = load_inkling2_module_tap_package_v2(
        args.output_dir, repo_root=ROOT, protocol_path=PROTOCOL_FILE
    )
    assert ingested["schema_version"] == INGESTION_SCHEMA_VERSION
    assert ingested["valid"] is True
    assert ingested["package_dir"] == str(args.output_dir.resolve())
    assert ingested["package_id"] == validation["package_id"]
    assert ingested["one_shot_run_id"] == RESERVED_RUN_ID
    assert ingested["protocol_id"] == (
        "neural_geometry_inkling2_module_tap_capture_protocol_v2"
    )
    assert ingested["protocol_canonical_sha256"] == PROTOCOL_CANONICAL_SHA256
    assert set(ingested["payloads"]) == {
        "plan",
        "rows",
        "summary",
        "manifest",
    }
    assert len(ingested["payloads"]["rows"]) == 2
    assert set(ingested["files"]) == {
        "plan",
        "visit_vectors",
        "summary",
        "manifest",
    }
    for role, entry in ingested["files"].items():
        assert entry["file_name"] == PACKAGE_ROLES[role]
        assert entry["path"] == str(
            (args.output_dir / PACKAGE_ROLES[role]).resolve()
        )
        assert entry["sha256"] == sha256_file(
            args.output_dir / PACKAGE_ROLES[role]
        )
        assert entry["size_bytes"] == (
            args.output_dir / PACKAGE_ROLES[role]
        ).stat().st_size
    assert ingested["files"]["plan"]["canonical_sha256"] == (
        canonical_json_sha256(ingested["payloads"]["plan"])
    )
    assert ingested["files"]["visit_vectors"]["canonical_sha256"] == (
        canonical_json_sha256(ingested["payloads"]["rows"])
    )
    assert ingested["validation_report"] == replayed


def test_end_to_end_fake_capture_abstains_on_degenerate_visit_zero(
    tmp_path: Path,
) -> None:
    args, validation, _model = _run_fake_capture(
        tmp_path, degenerate_visit0=True
    )
    assert validation["valid"] is True
    assert validation["capture_executed"] is True
    assert validation["group_count"] == 2
    assert validation["visit_state_count"] == 49
    assert validation["prompt_count"] == 16
    assert validation["tap_ids"] == list(TAP_IDS)
    assert validation["measured_vector_count"] == 2 * 142
    assert validation["abstained_vector_count"] == 2 * 3
    assert validation["not_applicable_count"] == 2 * 2
    assert validation["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 2 * 142,
        VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES: 2 * 3,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 2 * 2,
    }
    assert validation["routing_observation_count"] == 768
    assert validation["authorization_consumed"] is True

    rows = _read_vector_rows(args.output_dir)
    assert len(rows) == 2
    for row in rows:
        assert row["measured_vector_count"] == 142
        assert row["abstained_vector_count"] == 3
        assert row["not_applicable_count"] == 2
        for tap in ("visit_entry", "post_attention", "post_mlp"):
            tap_payload = row["taps"][tap]
            assert tap_payload["vector_status"]["0"] == (
                VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
            )
            assert tap_payload["vectors"]["0"] is None
            assert tap_payload["scale_fit"]["0"] is None
            assert tap_payload["abstained_count"] == 1
            assert tap_payload["measured_count"] == (
                48 if tap == "visit_entry" else 47
            )
            assert tap_payload["not_applicable_count"] == (
                0 if tap == "visit_entry" else 1
            )
        assert row["taps"]["visit_entry"]["vector_status"]["48"] == (
            VECTOR_STATUS_MEASURED
        )
        assert isinstance(
            row["taps"]["visit_entry"]["vectors"]["48"], list
        )

    replayed = validate_capture_package_v2(
        package_dir=args.output_dir,
        protocol_path=PROTOCOL_FILE,
        repo_root=ROOT,
    )
    assert replayed["valid"] is True
    assert replayed["measured_vector_count"] == 2 * 142
    assert replayed["abstained_vector_count"] == 2 * 3
    assert replayed["not_applicable_count"] == 4
    assert replayed["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 2 * 142,
        VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES: 2 * 3,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 4,
    }

    ingested = load_inkling2_module_tap_package_v2(
        args.output_dir, repo_root=ROOT, protocol_path=PROTOCOL_FILE
    )
    assert ingested["valid"] is True
    assert ingested["payloads"]["summary"]["abstained_vector_count"] == 6


def test_module_tap_v2_package_tamper_rejected(tmp_path: Path) -> None:
    args, _validation, _model = _run_fake_capture(tmp_path)
    valid_package = args.output_dir

    # Alter a measured vector without refreshing the manifest hash.
    altered = tmp_path / "altered"
    shutil.copytree(valid_package, altered)
    rows = _read_vector_rows(altered)
    rows[0]["taps"]["visit_entry"]["vectors"]["1"][0] += 100.0
    _write_vector_rows(altered, rows)
    with pytest.raises(ValueError, match="artifact binding failed"):
        validate_capture_package_v2(
            package_dir=altered,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Alter a measured vector to an invalid shape and refresh manifest hashes.
    shape_tamper = tmp_path / "shape-tamper"
    shutil.copytree(valid_package, shape_tamper)
    rows = _read_vector_rows(shape_tamper)
    rows[0]["taps"]["visit_entry"]["vectors"]["1"] = [0.1, 0.2]
    _write_vector_rows(shape_tamper, rows)
    _refresh_manifest_artifacts(shape_tamper)
    with pytest.raises(ValueError, match="vector shape drifted"):
        validate_capture_package_v2(
            package_dir=shape_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Status/vector mismatch: abstained status with a vector.
    status_tamper = tmp_path / "status-tamper"
    shutil.copytree(valid_package, status_tamper)
    rows = _read_vector_rows(status_tamper)
    rows[0]["taps"]["post_attention"]["vector_status"]["1"] = (
        VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
    )
    _write_vector_rows(status_tamper, rows)
    _refresh_manifest_artifacts(status_tamper)
    with pytest.raises(ValueError, match="abstained visit must not carry"):
        validate_capture_package_v2(
            package_dir=status_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Routing selection_counts total mismatch.
    routing_tamper = tmp_path / "routing-tamper"
    shutil.copytree(valid_package, routing_tamper)
    rows = _read_vector_rows(routing_tamper)
    counts = rows[0]["moe_routing"]["per_visit"]["0"]["selection_counts"]
    zero_index = next(
        index for index, count in enumerate(counts) if count == 0
    )
    counts[zero_index] = 1
    _write_vector_rows(routing_tamper, rows)
    _refresh_manifest_artifacts(routing_tamper)
    with pytest.raises(ValueError, match="selection_counts total drifted"):
        validate_capture_package_v2(
            package_dir=routing_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Extra file in the package.
    extra_file = tmp_path / "extra-file"
    shutil.copytree(valid_package, extra_file)
    (extra_file / "extra.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError, match="file set is not exact"):
        validate_capture_package_v2(
            package_dir=extra_file,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Corrupt a manifest artifact hash.
    manifest_tamper = tmp_path / "manifest-tamper"
    shutil.copytree(valid_package, manifest_tamper)
    manifest_path = manifest_tamper / PACKAGE_ROLES["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["plan"]["sha256"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="artifact binding failed"):
        validate_capture_package_v2(
            package_dir=manifest_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Extra key in a vector row.
    extra_key_tamper = tmp_path / "extra-key-tamper"
    shutil.copytree(valid_package, extra_key_tamper)
    rows = _read_vector_rows(extra_key_tamper)
    rows[0]["unexpected"] = True
    _write_vector_rows(extra_key_tamper, rows)
    _refresh_manifest_artifacts(extra_key_tamper)
    with pytest.raises(ValueError, match="keys drifted"):
        validate_capture_package_v2(
            package_dir=extra_key_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Extra key in a routing per-visit entry.
    routing_key_tamper = tmp_path / "routing-key-tamper"
    shutil.copytree(valid_package, routing_key_tamper)
    rows = _read_vector_rows(routing_key_tamper)
    rows[0]["moe_routing"]["per_visit"]["0"]["unexpected"] = 1
    _write_vector_rows(routing_key_tamper, rows)
    _refresh_manifest_artifacts(routing_key_tamper)
    with pytest.raises(ValueError, match="keys drifted"):
        validate_capture_package_v2(
            package_dir=routing_key_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Prompt text key rejected explicitly.
    prompt_text_tamper = tmp_path / "prompt-text-tamper"
    shutil.copytree(valid_package, prompt_text_tamper)
    rows = _read_vector_rows(prompt_text_tamper)
    rows[0]["prompt_text_sha256s"] = ["0" * 64]
    _write_vector_rows(prompt_text_tamper, rows)
    _refresh_manifest_artifacts(prompt_text_tamper)
    with pytest.raises(ValueError, match="persisted prompt text"):
        validate_capture_package_v2(
            package_dir=prompt_text_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )


def test_failure_receipt_preserved_on_loader_error(tmp_path: Path) -> None:
    args = _make_args(tmp_path)

    def failing_loader(_: Path):
        raise RuntimeError("synthetic model load failure")

    with pytest.raises(RuntimeError, match="synthetic model load failure"):
        run_capture_v2(
            args,
            model_loader=failing_loader,
            state_converter=lambda state: state,
            input_converter=lambda array: array,
            model_directory_validator=_fake_directory_validator,
        )
    assert args.attempt_receipt.is_file()
    assert args.failure_receipt.is_file()
    assert not args.output_dir.exists()
    failure = json.loads(
        args.failure_receipt.read_text(encoding="utf-8")
    )
    assert failure["schema_version"] == FAILURE_SCHEMA_VERSION
    assert failure["one_shot_run_id"] == RESERVED_RUN_ID
    assert failure["protocol_canonical_sha256"] == PROTOCOL_CANONICAL_SHA256
    assert failure["authorization_consumed"] is True
    assert failure["atomic_package_published"] is False
    assert failure["replication_opened"] is False
    assert failure["scientific_falsifier"] is False
    assert failure["error_type"] == "RuntimeError"
    assert failure["error_message"] == "synthetic model load failure"


def test_routing_determinism_failure_aborts_and_preserves_failure_receipt(
    tmp_path: Path,
) -> None:
    args = _make_args(tmp_path)
    fake_model = _FakeInklingModel(alternating_routing=True)
    with pytest.raises(
        ValueError, match="repeated-forward determinism check failed"
    ):
        run_capture_v2(
            args,
            model_loader=lambda _: (fake_model, _fake_processor),
            state_converter=lambda state: state,
            input_converter=lambda array: array,
            model_directory_validator=_fake_directory_validator,
        )
    assert args.attempt_receipt.is_file()
    assert args.failure_receipt.is_file()
    assert not args.output_dir.exists()
    failure = json.loads(
        args.failure_receipt.read_text(encoding="utf-8")
    )
    assert failure["schema_version"] == FAILURE_SCHEMA_VERSION
    assert failure["error_type"] == "ValueError"
    assert failure["authorization_consumed"] is True


def test_validate_protocol_cli_prints_report(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "--validate-protocol",
            "--repo-root",
            str(ROOT),
            "--protocol",
            str(PROTOCOL_FILE),
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["execution_authorized"] is False
    assert report["authorization_consumed"] is False
    assert report["authorization_flag"] == AUTHORIZATION_FLAG
    assert report["reserved_run_id"] == RESERVED_RUN_ID
    assert report["tap_ids"] == list(TAP_IDS)
    assert report["tap_visit_count_per_group"] == 193
    assert report["prompt_count"] == 16
    assert report["prompt_set_count"] == 2
    assert report["sliding_window_size"] == 1024


def test_validate_package_cli_prints_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args, validation, _model = _run_fake_capture(tmp_path)
    exit_code = main(
        [
            "--validate-package",
            str(args.output_dir),
            "--repo-root",
            str(ROOT),
            "--protocol",
            str(PROTOCOL_FILE),
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["package_id"] == validation["package_id"]
    assert report["group_count"] == 2
    assert report["visit_state_count"] == 49
    assert report["prompt_count"] == 16
    assert report["tap_ids"] == list(TAP_IDS)
    assert report["tap_visit_count_per_group"] == 193
    assert report["routing_observation_count"] == 768
