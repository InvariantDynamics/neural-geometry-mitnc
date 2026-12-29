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
from neural_geometry.inkling2_model_atlas_capture import (
    AUTHORIZATION_FLAG,
    FAILURE_SCHEMA_VERSION,
    PACKAGE_ROLES,
    PROTOCOL_PATH,
    REFUSAL_SCHEMA_VERSION,
    main,
    run_capture,
    validate_capture_package,
    validate_capture_protocol,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_FILE = ROOT / PROTOCOL_PATH
RESERVED_RUN_ID = "pythia410m-inkling2-mini-model-atlas-capture-20261227-v1"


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
            offset = float(visit + 1)
            values = np.sin(positions * phase + offset) + np.cos(
                positions * (phase + 0.5) + offset * 0.25
            )
            hidden_states.append(values.reshape(batch, length, 8).astype(np.float32))
        return SimpleNamespace(hidden_states=hidden_states)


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
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps(_frozen_config()), encoding="utf-8"
    )
    return model_dir


def _make_args(tmp_path: Path, *, authorized: bool = True) -> argparse.Namespace:
    return argparse.Namespace(
        repo_root=ROOT,
        protocol=PROTOCOL_FILE,
        model_dir=_make_model_dir(tmp_path),
        output_dir=tmp_path / "outside" / "package",
        attempt_receipt=tmp_path / "outside" / "attempt-receipt.json",
        failure_receipt=tmp_path / "outside" / "failure-receipt.json",
        authorize_inkling2_model_atlas_capture_one_shot=authorized,
    )


def _run_fake_capture(
    tmp_path: Path, *, progress=None
) -> tuple[argparse.Namespace, dict]:
    args = _make_args(tmp_path)
    fake_model = _FakeModel()
    validation = run_capture(
        args,
        model_loader=lambda _: (fake_model, _fake_processor),
        state_converter=lambda state: state,
        input_converter=lambda array: array,
        model_directory_validator=_fake_directory_validator,
        progress=progress,
    )
    return args, validation


def _read_visit_rows(package_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (package_dir / PACKAGE_ROLES["visit_vectors"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]


def test_protocol_validates_with_no_authority() -> None:
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    report = validate_capture_protocol(protocol, repo_root=ROOT)
    assert report["valid"] is True
    assert report["execution_authorized"] is False
    assert report["authorization_consumed"] is False
    assert report["reserved_run_id"] == RESERVED_RUN_ID
    assert report["visit_state_count"] == 49
    assert report["opened_group_count"] == 26
    assert report["authorization_flag"] == AUTHORIZATION_FLAG

    tampered_flag = copy.deepcopy(protocol)
    tampered_flag["authorization_flag"] = "--authorize-inkling2-model-atlas-capture"
    with pytest.raises(ValueError):
        validate_capture_protocol(tampered_flag, repo_root=ROOT)

    tampered_authorization = copy.deepcopy(protocol)
    tampered_authorization["authorization"]["execution_authorized"] = True
    with pytest.raises(ValueError):
        validate_capture_protocol(tampered_authorization, repo_root=ROOT)

    tampered_content = copy.deepcopy(protocol)
    tampered_content["claim_boundary"] = "tampered"
    with pytest.raises(ValueError):
        validate_capture_protocol(tampered_content, repo_root=ROOT)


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
    captured = capsys.readouterr()
    refusal = json.loads(captured.out)
    assert refusal["schema_version"] == REFUSAL_SCHEMA_VERSION
    assert refusal["authorized"] is False
    assert refusal["refusal"] == "missing_authorization_flag"
    assert refusal["authorization_flag"] == AUTHORIZATION_FLAG
    assert refusal["model_access_performed"] is False
    assert refusal["live_session_opened"] is False
    assert refusal["capture_execution_authorized"] is False
    assert not repo_root.exists()

    args = _make_args(tmp_path, authorized=False)
    calls: list[str] = []

    def loader(_: Path):
        calls.append("loader")
        raise AssertionError("model loader must not be called without authorization")

    with pytest.raises(RuntimeError, match=AUTHORIZATION_FLAG.replace("--", "")):
        run_capture(args, model_loader=loader)
    assert calls == []
    assert not args.output_dir.exists()
    assert not args.attempt_receipt.exists()
    assert not args.failure_receipt.exists()


def test_end_to_end_fake_capture_package_and_validation(tmp_path: Path) -> None:
    progress: list[dict] = []
    args, validation = _run_fake_capture(tmp_path, progress=progress.append)

    assert validation["valid"] is True
    assert validation["capture_executed"] is True
    assert validation["group_count"] == 26
    assert validation["visit_state_count"] == 49
    assert validation["replication_opened"] is False
    assert validation["scientific_claim_ready"] is False
    assert validation["authorization_consumed"] is True
    assert validation["capture_complete"] is True
    assert len(progress) == 26
    assert args.output_dir.is_dir()
    assert args.attempt_receipt.is_file()
    assert not args.failure_receipt.exists()
    assert {path.name for path in args.output_dir.iterdir()} == set(
        PACKAGE_ROLES.values()
    )

    attempt = json.loads(args.attempt_receipt.read_text(encoding="utf-8"))
    assert attempt["authorization_consumed"] is True
    assert attempt["model_load_is_next_guarded_action"] is True
    assert attempt["replication_authorized"] is False

    plan = json.loads(
        (args.output_dir / PACKAGE_ROLES["plan"]).read_text(encoding="utf-8")
    )
    assert plan["schema_version"] == "sno.inkling2_model_atlas_capture_plan.v1"
    assert plan["visit_state_count"] == 49
    assert plan["capture_visits"] == list(range(49))
    assert plan["determinism_check"]["passed"] is True
    assert plan["determinism_check"]["max_absolute_difference"] == 0.0
    assert plan["determinism_check"]["visit_state_count"] == 49
    assert plan["raw_payloads_persisted"] is False
    assert plan["prompt_text_persisted"] is False
    assert plan["hidden_states_persisted"] is False
    assert plan["logits_persisted"] is False

    summary = json.loads(
        (args.output_dir / PACKAGE_ROLES["summary"]).read_text(encoding="utf-8")
    )
    assert summary["group_count"] == 26
    assert summary["visit_state_count"] == 49
    assert summary["capture_complete"] is True
    assert summary["analysis_performed"] is False
    assert summary["atlas_admission_established"] is False
    assert summary["scientific_claim_ready"] is False
    assert summary["evidence_stage"] == "E1"

    rows = _read_visit_rows(args.output_dir)
    assert len(rows) == 26
    expected_keys = {str(visit) for visit in range(49)}
    role_counts = {
        "shortcut_training": 0,
        "shortcut_calibration": 0,
        "primary_evaluation": 0,
    }
    for row in rows:
        assert row["schema_version"] == (
            "sno.inkling2_model_atlas_capture_visit_vectors.v1"
        )
        assert row["observed_visit_indices"] == list(range(49))
        assert set(row["vectors"]) == expected_keys
        assert set(row["scale_fit"]) == expected_keys
        assert "prompt_text_sha256s" not in row
        role_counts[row["role"]] += 1
        for key in expected_keys:
            vector = row["vectors"][key]
            assert len(vector) == 4
            assert all(math.isfinite(value) for value in vector)
            scale = row["scale_fit"][key]
            assert math.isfinite(scale) and scale > 0.0
    assert role_counts == {
        "shortcut_training": 14,
        "shortcut_calibration": 6,
        "primary_evaluation": 6,
    }

    all_text = "".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in args.output_dir.iterdir()
        if path.is_file()
    )
    assert "Monday is the same weekday as" not in all_text

    replayed = validate_capture_package(
        package_dir=args.output_dir,
        protocol_path=PROTOCOL_FILE,
        repo_root=ROOT,
    )
    assert replayed["valid"] is True
    assert replayed["package_id"] == validation["package_id"]
    assert replayed["one_shot_run_id"] == RESERVED_RUN_ID
    assert replayed["group_count"] == 26
    assert replayed["visit_state_count"] == 49
    assert replayed["scientific_claim_ready"] is False


def test_capture_package_tamper_rejected(tmp_path: Path) -> None:
    args, _ = _run_fake_capture(tmp_path)
    valid_package = args.output_dir

    # Tamper with a vector value without updating the manifest.
    vector_tamper = tmp_path / "vector-tamper"
    shutil.copytree(valid_package, vector_tamper)
    rows = _read_visit_rows(vector_tamper)
    rows[0]["vectors"]["0"][0] = float(rows[0]["vectors"]["0"][0]) + 0.5
    (vector_tamper / PACKAGE_ROLES["visit_vectors"]).write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        validate_capture_package(
            package_dir=vector_tamper,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Add an extra file to the package.
    extra_file = tmp_path / "extra-file"
    shutil.copytree(valid_package, extra_file)
    (extra_file / "extra.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_capture_package(
            package_dir=extra_file,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )

    # Tamper with a manifest artifact hash.
    manifest_tamper = tmp_path / "manifest-tamper"
    shutil.copytree(valid_package, manifest_tamper)
    manifest_path = manifest_tamper / PACKAGE_ROLES["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["plan"]["sha256"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        validate_capture_package(
            package_dir=manifest_tamper,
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
    failure = json.loads(args.failure_receipt.read_text(encoding="utf-8"))
    assert failure["schema_version"] == FAILURE_SCHEMA_VERSION
    assert failure["authorization_consumed"] is True
    assert failure["atomic_package_published"] is False
    assert failure["replication_opened"] is False
    assert failure["scientific_falsifier"] is False
    assert failure["error_type"] == "RuntimeError"
    assert failure["error_message"] == "synthetic model load failure"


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
