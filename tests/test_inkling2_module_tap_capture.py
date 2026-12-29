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
from neural_geometry.inkling2_module_tap_capture import (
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
    SUMMARY_SCHEMA_VERSION,
    TAP_IDS,
    TAP_VISIT_COUNT_PER_GROUP,
    VALIDATION_SCHEMA_VERSION,
    VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES,
    VECTOR_STATUS_ENUM,
    VECTOR_STATUS_MEASURED,
    VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT,
    VECTORS_SCHEMA_VERSION,
    VISIT_INDICES_BY_TAP,
    load_inkling2_module_tap_package,
    main,
    run_capture,
    validate_module_tap_package,
    validate_module_tap_protocol,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_FILE = ROOT / PROTOCOL_PATH
PROMPT_TEXT_SUBSTRING = "Monday is the same weekday as"
EXPECTED_PROMPT_COUNT = 741
EXPECTED_ACTIVE_TOKEN_COUNT = 12771
HIDDEN_SIZE = 8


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
        # Deterministic token length calibrated so the frozen 741-prompt roster
        # sums to the frozen 12771 active tokens.
        length = (
            16
            + (len(value) % 4)
            - (1 if len(value) % 22 == 6 else 0)
        )
        rows.append([digest[i % len(digest)] % 251 for i in range(length)])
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
    (model_dir / "config.json").write_text(
        json.dumps(_frozen_config()), encoding="utf-8"
    )
    return model_dir


class _FakeMLP:
    def unreduced(self, x, x32, *, sorted_rows=False):
        if sorted_rows is not True:
            raise AssertionError("FakeMLP.unreduced must be called sorted_rows=True")
        return x * 1.5 + 0.25, x32 * 1.5 + 0.25, None


class _FakeLayer:
    def __init__(self, layer_index: int) -> None:
        self.layer_index = layer_index
        self.mlp = _FakeMLP()
        self._post = self._post_impl
        self._post_compiled = self._post
        self._post_exact = self._post

    def _post_attn(self, out, gate, h_in, mlp_blocks, s2, messages=None):
        residual = out + 0.25 * h_in + 0.02 * float(self.layer_index + 1)
        x = residual + 0.0625
        return residual, x, x, s2

    def _post_mlp(self, residual, z, zw, s3, h_in, rows):
        h_out = residual + 0.125 * z - 0.03125
        return h_out, s3

    def _post_impl(self, out, gate, h_in, mlp_blocks, s2, s3, messages=None):
        residual, x, x32, s2 = self._post_attn(
            out, gate, h_in, mlp_blocks, s2, messages
        )
        z, zw, rows = self.mlp.unreduced(x, x32, sorted_rows=True)
        h_out, s3 = self._post_mlp(residual, z, zw, s3, h_in, rows)
        return h_out, s2, s3

    def __call__(self, h, blocks, cache=None, bank=None, tau=None):
        out = h * 0.5 + 0.01 * float(self.layer_index + 1)
        result, _, _ = self._post_compiled(
            out, None, h, blocks, None, None, None
        )
        return result


class _FakeInklingModel:
    """Deterministic fake with 24 layers and optional visit-0 degeneracy.

    The visit-entry state at visit 0 is identical across prompts when
    ``degenerate_visit0`` is true; prompt dependence is re-injected after
    visit 0 so later visits remain measurable.
    """

    def __init__(
        self,
        *,
        degenerate_visit0: bool = False,
        non_deterministic: bool = False,
    ) -> None:
        self.degenerate_visit0 = degenerate_visit0
        self.non_deterministic = non_deterministic
        self.calls = 0
        self.layers = [_FakeLayer(index) for index in range(24)]
        self.schedule = observer.build_visit_schedule()
        self.language_model = self._call

    def _call(self, input_ids, *, capture_layer_ids, return_hidden):
        assert capture_layer_ids == []
        assert return_hidden is True
        self.calls += 1
        ids = np.asarray(input_ids, dtype=np.int64)
        batch, length = ids.shape
        base_seed = int.from_bytes(
            hashlib.sha256(ids.tobytes()).digest()[:8], "little"
        )
        phase = float(base_seed % 9973 + 1)
        positions = (
            np.arange(batch * length * HIDDEN_SIZE, dtype=np.float64)
            / float(HIDDEN_SIZE)
            + 1.0
        )
        prompt_signal = (
            np.sin(positions * phase) + np.cos(positions * (phase + 0.5))
        ).reshape(batch, length, HIDDEN_SIZE).astype(np.float32)
        if self.non_deterministic:
            prompt_signal = prompt_signal + 0.01 * float(self.calls)
        h = (
            np.ones((batch, length, HIDDEN_SIZE), dtype=np.float32)
            if self.degenerate_visit0
            else prompt_signal
        )
        blocks = []
        for visit_index, (layer_index, _pass_index) in enumerate(
            self.schedule
        ):
            if self.degenerate_visit0 and visit_index == 1:
                h = h + prompt_signal
            h = self.layers[layer_index](h, blocks)
        final_readout = h / (
            np.linalg.norm(h, axis=-1, keepdims=True) + 1.0
        )
        return SimpleNamespace(hidden_states=[final_readout])


def _make_args(tmp_path: Path, *, authorized: bool = True) -> argparse.Namespace:
    return argparse.Namespace(
        repo_root=ROOT,
        protocol=PROTOCOL_FILE,
        model_dir=_make_model_dir(tmp_path),
        output_dir=tmp_path / "outside" / "package",
        attempt_receipt=tmp_path / "outside" / "attempt-receipt.json",
        failure_receipt=tmp_path / "outside" / "failure-receipt.json",
        authorize_inkling2_module_tap_capture_one_shot=authorized,
    )


def _run_fake_capture(
    tmp_path: Path,
    *,
    degenerate_visit0: bool = False,
    non_deterministic: bool = False,
    progress=None,
) -> tuple[argparse.Namespace, dict, _FakeInklingModel]:
    args = _make_args(tmp_path)
    fake_model = _FakeInklingModel(
        degenerate_visit0=degenerate_visit0,
        non_deterministic=non_deterministic,
    )
    validation = run_capture(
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
        for line in (package_dir / PACKAGE_ROLES["vectors"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]


def _write_vector_rows(package_dir: Path, rows: list[dict]) -> None:
    (package_dir / PACKAGE_ROLES["vectors"]).write_text(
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


def test_protocol_validates_with_no_authority() -> None:
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    report = validate_module_tap_protocol(protocol, repo_root=ROOT)
    assert report["valid"] is True
    assert report["schema_version"] == PROTOCOL_VALIDATION_SCHEMA_VERSION
    assert report["execution_authorized"] is False
    assert report["authorization_consumed"] is False
    assert report["tap_ids"] == list(TAP_IDS)
    assert report["visit_state_count"] == 49
    assert report["tap_visit_count_per_group"] == 145
    assert report["opened_group_count"] == 26
    assert report["authorization_flag"] == AUTHORIZATION_FLAG
    assert report["reserved_run_id"] == RESERVED_RUN_ID
    assert report["canonical_sha256"] == PROTOCOL_CANONICAL_SHA256
    assert (
        report["protocol_id"]
        == "neural_geometry_inkling2_module_tap_capture_protocol_v1"
    )

    tamper_cases: list[dict] = []

    tampered_flag = copy.deepcopy(protocol)
    tampered_flag["authorization_flag"] = (
        "--authorize-inkling2-model-atlas-capture-one-shot"
    )
    tamper_cases.append(tampered_flag)

    tampered_authorization = copy.deepcopy(protocol)
    tampered_authorization["authorization"]["execution_authorized"] = True
    tamper_cases.append(tampered_authorization)

    tampered_taps = copy.deepcopy(protocol)
    tampered_taps["tap_protocol"]["tap_ids"] = [
        "visit_entry",
        "post_attention",
    ]
    tamper_cases.append(tampered_taps)

    tampered_overlay_sha = copy.deepcopy(protocol)
    tampered_overlay_sha["tap_protocol"]["runtime_overlay"][
        "omlx_patch_file_sha256"
    ]["model.py"] = "0" * 64
    tamper_cases.append(tampered_overlay_sha)

    tampered_overlay_flag = copy.deepcopy(protocol)
    tampered_overlay_flag["tap_protocol"]["runtime_overlay"][
        "omlx_patch_files_modified"
    ] = True
    tamper_cases.append(tampered_overlay_flag)

    tampered_predecessor = copy.deepcopy(protocol)
    tampered_predecessor["predecessor_bindings"][0][
        "reopens_consumed_split"
    ] = True
    tamper_cases.append(tampered_predecessor)

    tampered_predecessor_status = copy.deepcopy(protocol)
    tampered_predecessor_status["predecessor_bindings"][1][
        "status"
    ] = "RETRY_ALLOWED"
    tamper_cases.append(tampered_predecessor_status)

    tampered_content = copy.deepcopy(protocol)
    tampered_content["claim_boundary"] = "tampered"
    tamper_cases.append(tampered_content)

    tampered_package = copy.deepcopy(protocol)
    tampered_package["package_contract"]["complete_file_count"] = 3
    tamper_cases.append(tampered_package)

    for tampered in tamper_cases:
        with pytest.raises(
            ValueError,
            match="Inkling2 module-tap capture protocol validation failed",
        ):
            validate_module_tap_protocol(tampered, repo_root=ROOT)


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
    assert refusal["schema_version"] == REFUSAL_SCHEMA_VERSION
    assert refusal["authorized"] is False
    assert refusal["refusal"] == "missing_authorization_flag"
    assert refusal["authorization_flag"] == AUTHORIZATION_FLAG
    assert refusal["model_access_performed"] is False
    assert refusal["live_session_opened"] is False
    assert refusal["capture_execution_authorized"] is False
    assert AUTHORIZATION_FLAG in refusal["message"]
    assert not repo_root.exists()

    args = _make_args(tmp_path, authorized=False)
    calls: list[str] = []

    def loader(_: Path):
        calls.append("loader")
        raise AssertionError(
            "model loader must not be called without authorization"
        )

    with pytest.raises(RuntimeError, match=AUTHORIZATION_FLAG):
        run_capture(args, model_loader=loader)
    assert calls == []
    assert not args.output_dir.exists()
    assert not args.attempt_receipt.exists()
    assert not args.failure_receipt.exists()


def test_end_to_end_fake_module_tap_capture(tmp_path: Path) -> None:
    progress: list[dict] = []
    args, validation, _model = _run_fake_capture(
        tmp_path, progress=progress.append
    )

    assert validation["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert validation["valid"] is True
    assert validation["capture_executed"] is True
    assert validation["group_count"] == 26
    assert validation["visit_state_count"] == 49
    assert validation["tap_ids"] == list(TAP_IDS)
    assert validation["tap_visit_count_per_group"] == TAP_VISIT_COUNT_PER_GROUP
    assert validation["measured_vector_count"] == 26 * 145
    assert validation["abstained_vector_count"] == 0
    assert validation["not_applicable_count"] == 26 * 2
    assert validation["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 26 * 145,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 26 * 2,
    }
    assert validation["replication_opened"] is False
    assert validation["scientific_claim_ready"] is False
    assert validation["authorization_consumed"] is True
    assert validation["capture_complete"] is True

    assert len(progress) == 26
    for index, event in enumerate(progress):
        assert event["phase"] == "group"
        assert event["index"] == index + 1
        assert event["measured_vector_count"] == 145
        assert event["abstained_vector_count"] == 0
        assert event["not_applicable_count"] == 2
        assert event["active_tokens"] > 0
        assert isinstance(event["visit_entry_visit48_vector"], list)
        assert len(event["visit_entry_visit48_vector"]) == 4
        event_text = json.dumps(event)
        assert PROMPT_TEXT_SUBSTRING not in event_text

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
    assert plan["tap_ids"] == list(TAP_IDS)
    assert plan["capture_visits"] == list(range(49))
    assert plan["visit_state_count"] == 49
    assert plan["determinism_check"] == {
        "checked": True,
        "tap_ids": list(TAP_IDS),
        "tap_visit_count": 145,
        "max_absolute_difference": 0.0,
        "passed": True,
    }
    assert plan["timings"]["prompt_count"] == EXPECTED_PROMPT_COUNT
    assert plan["timings"]["active_token_count"] == EXPECTED_ACTIVE_TOKEN_COUNT
    assert plan["timings"]["measured_vector_count"] == 26 * 145
    assert plan["timings"]["abstained_vector_count"] == 0
    assert plan["timings"]["not_applicable_count"] == 52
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
    assert summary["group_count"] == 26
    assert summary["visit_state_count"] == 49
    assert summary["tap_ids"] == list(TAP_IDS)
    assert summary["tap_visit_count_per_group"] == 145
    assert summary["observed_visit_indices"] == list(range(49))
    assert summary["measured_vector_count"] == 26 * 145
    assert summary["abstained_vector_count"] == 0
    assert summary["not_applicable_count"] == 52
    assert summary["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 26 * 145,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 52,
    }
    assert summary["capture_complete"] is True
    assert summary["authorization_consumed"] is True
    assert summary["replication_opened"] is False
    assert summary["retry_under_same_protocol_authorized"] is False
    assert summary["analysis_performed"] is False
    assert summary["atlas_admission_established"] is False
    assert summary["scientific_claim_ready"] is False
    assert summary["evidence_stage"] == "E1"
    assert summary["claim_classification"] == (
        "full_model_capture_metadata_only_no_scientific_claim"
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
        "neural_geometry_inkling2_module_tap_capture_protocol_v1"
    )
    assert manifest["protocol_canonical_sha256"] == PROTOCOL_CANONICAL_SHA256
    assert manifest["record_count"] == 26
    assert manifest["visit_state_count"] == 49
    assert manifest["tap_ids"] == list(TAP_IDS)
    assert manifest["tap_visit_count_per_group"] == 145
    assert manifest["measured_vector_count"] == 26 * 145
    assert manifest["abstained_vector_count"] == 0
    assert manifest["not_applicable_count"] == 52
    assert manifest["complete"] is True
    assert manifest["atomic_publish"] is True
    assert manifest["manifest_written_last"] is True
    assert manifest["authorization_consumed"] is True
    assert manifest["replication_opened"] is False
    assert manifest["retry_under_same_protocol_authorized"] is False
    assert manifest["raw_payloads_persisted"] is False
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    assert manifest["claims_not_supported"] == protocol["claims_not_supported"]

    rows = _read_vector_rows(args.output_dir)
    assert len(rows) == 26
    expected_keys = {str(visit) for visit in range(49)}
    role_counts = {
        "shortcut_training": 0,
        "shortcut_calibration": 0,
        "primary_evaluation": 0,
    }
    group_ids: set[str] = set()
    visit_entry_visit0_vectors: set[tuple[float, ...]] = set()
    for row in rows:
        assert row["schema_version"] == VECTORS_SCHEMA_VERSION
        assert row["group_id"] not in group_ids
        group_ids.add(row["group_id"])
        assert "prompt_text_sha256s" not in row
        assert "prompt_texts" not in row
        assert set(row["taps"]) == set(TAP_IDS)
        assert row["measured_vector_count"] == 145
        assert row["abstained_vector_count"] == 0
        assert row["not_applicable_count"] == 2
        for tap in TAP_IDS:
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
        visit_entry_visit0_vectors.add(
            tuple(row["taps"]["visit_entry"]["vectors"]["0"])
        )
        role_counts[row["role"]] += 1
    assert role_counts == {
        "shortcut_training": 14,
        "shortcut_calibration": 6,
        "primary_evaluation": 6,
    }
    assert len(visit_entry_visit0_vectors) > 1

    all_text = "".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in args.output_dir.iterdir()
        if path.is_file()
    )
    assert PROMPT_TEXT_SUBSTRING not in all_text
    assert "prompt_text_sha256s" not in all_text

    replayed = validate_module_tap_package(
        package_dir=args.output_dir,
        protocol_path=PROTOCOL_FILE,
        repo_root=ROOT,
    )
    assert replayed["valid"] is True
    assert replayed["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert replayed["package_id"] == validation["package_id"]
    assert replayed["one_shot_run_id"] == RESERVED_RUN_ID
    assert replayed["tap_ids"] == list(TAP_IDS)
    assert replayed["tap_visit_count_per_group"] == 145
    assert replayed["measured_vector_count"] == 26 * 145
    assert replayed["abstained_vector_count"] == 0
    assert replayed["not_applicable_count"] == 52
    assert replayed["authorization_consumed"] is True
    assert replayed["replication_opened"] is False
    assert replayed["scientific_claim_ready"] is False
    assert replayed["capture_complete"] is True

    ingested = load_inkling2_module_tap_package(
        args.output_dir, repo_root=ROOT, protocol_path=PROTOCOL_FILE
    )
    assert ingested["schema_version"] == INGESTION_SCHEMA_VERSION
    assert ingested["valid"] is True
    assert ingested["package_dir"] == str(args.output_dir.resolve())
    assert ingested["package_id"] == validation["package_id"]
    assert ingested["one_shot_run_id"] == RESERVED_RUN_ID
    assert ingested["protocol_id"] == (
        "neural_geometry_inkling2_module_tap_capture_protocol_v1"
    )
    assert ingested["protocol_canonical_sha256"] == PROTOCOL_CANONICAL_SHA256
    assert set(ingested["payloads"]) == {
        "plan",
        "rows",
        "summary",
        "manifest",
    }
    assert len(ingested["payloads"]["rows"]) == 26
    assert set(ingested["files"]) == {
        "plan",
        "vectors",
        "summary",
        "manifest",
    }
    for role, entry in ingested["files"].items():
        assert entry["file_name"] == PACKAGE_ROLES[role]
        assert entry["path"] == str(
            (args.output_dir / PACKAGE_ROLES[role]).resolve()
        )
        assert entry["sha256"] == sha256_file(args.output_dir / PACKAGE_ROLES[role])
        assert entry["size_bytes"] == (
            args.output_dir / PACKAGE_ROLES[role]
        ).stat().st_size
    assert ingested["files"]["plan"]["canonical_sha256"] == (
        canonical_json_sha256(ingested["payloads"]["plan"])
    )
    assert ingested["files"]["vectors"]["canonical_sha256"] == (
        canonical_json_sha256(ingested["payloads"]["rows"])
    )
    assert ingested["validation_report"] == replayed


def test_end_to_end_fake_module_tap_capture_abstains_on_degenerate_visit_zero(
    tmp_path: Path,
) -> None:
    args, validation, _model = _run_fake_capture(
        tmp_path, degenerate_visit0=True
    )

    assert validation["valid"] is True
    assert validation["capture_executed"] is True
    assert validation["group_count"] == 26
    assert validation["visit_state_count"] == 49
    assert validation["tap_ids"] == list(TAP_IDS)
    assert validation["measured_vector_count"] == 26 * 142
    assert validation["abstained_vector_count"] == 26 * 3
    assert validation["not_applicable_count"] == 26 * 2
    assert validation["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 26 * 142,
        VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES: 26 * 3,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 26 * 2,
    }
    assert validation["authorization_consumed"] is True

    rows = _read_vector_rows(args.output_dir)
    assert len(rows) == 26
    for row in rows:
        assert row["measured_vector_count"] == 142
        assert row["abstained_vector_count"] == 3
        assert row["not_applicable_count"] == 2
        for tap in TAP_IDS:
            tap_payload = row["taps"][tap]
            assert tap_payload["vector_status"]["0"] == (
                VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
            )
            assert tap_payload["vectors"]["0"] is None
            assert tap_payload["scale_fit"]["0"] is None
            assert tap_payload["measured_count"] == (
                48 if tap == "visit_entry" else 47
            )
            assert tap_payload["abstained_count"] == 1
            assert tap_payload["not_applicable_count"] == (
                0 if tap == "visit_entry" else 1
            )
        assert row["taps"]["visit_entry"]["vector_status"]["48"] == (
            VECTOR_STATUS_MEASURED
        )
        assert isinstance(
            row["taps"]["visit_entry"]["vectors"]["48"], list
        )

    replayed = validate_module_tap_package(
        package_dir=args.output_dir,
        protocol_path=PROTOCOL_FILE,
        repo_root=ROOT,
    )
    assert replayed["valid"] is True
    assert replayed["measured_vector_count"] == 26 * 142
    assert replayed["abstained_vector_count"] == 26 * 3
    assert replayed["not_applicable_count"] == 26 * 2
    assert replayed["vector_status_counts"] == {
        VECTOR_STATUS_MEASURED: 26 * 142,
        VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES: 26 * 3,
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT: 26 * 2,
    }

    ingested = load_inkling2_module_tap_package(
        args.output_dir, repo_root=ROOT, protocol_path=PROTOCOL_FILE
    )
    assert ingested["valid"] is True
    assert ingested["payloads"]["summary"]["abstained_vector_count"] == 78


def test_module_tap_package_tamper_rejected(tmp_path: Path) -> None:
    args, _validation, _model = _run_fake_capture(
        tmp_path, degenerate_visit0=True
    )
    valid_package = args.output_dir

    # Alter a measured vector without refreshing the manifest hash.
    altered = tmp_path / "altered"
    shutil.copytree(valid_package, altered)
    rows = _read_vector_rows(altered)
    rows[0]["taps"]["visit_entry"]["vectors"]["1"][0] += 100.0
    _write_vector_rows(altered, rows)
    with pytest.raises(ValueError, match="artifact binding failed"):
        validate_module_tap_package(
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
        validate_module_tap_package(
            package_dir=shape_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Add an extra file to the package.
    extra_file = tmp_path / "extra-file"
    shutil.copytree(valid_package, extra_file)
    (extra_file / "extra.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError, match="file set is not exact"):
        validate_module_tap_package(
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
        validate_module_tap_package(
            package_dir=manifest_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Make a NOT_APPLICABLE_FINAL_READOUT cell carry a vector and scale fit.
    not_applicable_tamper = tmp_path / "not-applicable-tamper"
    shutil.copytree(valid_package, not_applicable_tamper)
    rows = _read_vector_rows(not_applicable_tamper)
    rows[0]["taps"]["post_attention"]["vectors"]["48"] = [0.0, 0.0, 0.0, 0.0]
    rows[0]["taps"]["post_attention"]["scale_fit"]["48"] = 1.0
    _write_vector_rows(not_applicable_tamper, rows)
    _refresh_manifest_artifacts(not_applicable_tamper)
    with pytest.raises(ValueError, match="not-applicable visit"):
        validate_module_tap_package(
            package_dir=not_applicable_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Make a NOT_APPLICABLE status appear on visit_entry.
    wrong_tap_tamper = tmp_path / "wrong-tap-tamper"
    shutil.copytree(valid_package, wrong_tap_tamper)
    rows = _read_vector_rows(wrong_tap_tamper)
    rows[0]["taps"]["visit_entry"]["vector_status"]["48"] = (
        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT
    )
    rows[0]["taps"]["visit_entry"]["vectors"]["48"] = None
    rows[0]["taps"]["visit_entry"]["scale_fit"]["48"] = None
    _write_vector_rows(wrong_tap_tamper, rows)
    _refresh_manifest_artifacts(wrong_tap_tamper)
    with pytest.raises(ValueError, match="only allowed for post taps"):
        validate_module_tap_package(
            package_dir=wrong_tap_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Tamper with summary totals and refresh manifest hashes.
    summary_tamper = tmp_path / "summary-tamper"
    shutil.copytree(valid_package, summary_tamper)
    summary_path = summary_tamper / PACKAGE_ROLES["summary"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["measured_vector_count"] += 1
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _refresh_manifest_artifacts(summary_tamper)
    with pytest.raises(ValueError):
        validate_module_tap_package(
            package_dir=summary_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )


def test_failure_receipt_preserved(tmp_path: Path) -> None:
    args = _make_args(tmp_path)

    def failing_loader(_: Path):
        raise RuntimeError("synthetic model load failure")

    with pytest.raises(RuntimeError, match="synthetic model load failure"):
        run_capture(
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
    assert failure["authorization_consumed"] is True
    assert failure["atomic_package_published"] is False
    assert failure["replication_opened"] is False
    assert failure["scientific_falsifier"] is False
    assert failure["error_type"] == "RuntimeError"
    assert failure["error_message"] == "synthetic model load failure"


def test_determinism_failure_aborts_and_preserves_failure_receipt(
    tmp_path: Path,
) -> None:
    args = _make_args(tmp_path)
    fake_model = _FakeInklingModel(non_deterministic=True)
    with pytest.raises(
        ValueError, match="repeated-forward determinism check failed"
    ):
        run_capture(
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
    assert report["tap_visit_count_per_group"] == 145


def test_validate_package_cli_prints_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args, _validation, _model = _run_fake_capture(tmp_path)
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
    assert report["package_id"] == _validation["package_id"]
    assert report["group_count"] == 26
    assert report["visit_state_count"] == 49
    assert report["tap_ids"] == list(TAP_IDS)
    assert report["tap_visit_count_per_group"] == 145
