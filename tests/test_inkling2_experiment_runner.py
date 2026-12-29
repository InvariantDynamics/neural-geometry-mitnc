from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_geometry import inkling2_observer as observer
from neural_geometry.inkling2_experiment_runner import (
    AUTHORIZATION_FLAG,
    PACKAGE_ROLES,
    PROTOCOL_PATH,
    run_experiment,
    validate_package,
    validate_protocol,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_FILE = ROOT / PROTOCOL_PATH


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
        hidden_states = []
        for visit in [*capture_layer_ids, 48]:
            rng = np.random.default_rng(base_seed + 1009 * int(visit))
            hidden_states.append(
                rng.normal(size=(batch, length, 8)).astype(np.float32)
            )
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
        authorize_inkling2_experiment_one_shot_v2=authorized,
    )


def test_protocol_validates_with_no_authority() -> None:
    report = validate_protocol(
        json.loads(PROTOCOL_FILE.read_text(encoding="utf-8")), repo_root=ROOT
    )
    assert report["valid"] is True
    assert report["cell_count"] == 9
    assert report["opened_group_count"] == 26
    assert report["authorization_flag"] == AUTHORIZATION_FLAG
    assert report["execution_authorized"] is False


def test_authorization_flag_is_checked_before_model_load(tmp_path: Path) -> None:
    args = _make_args(tmp_path, authorized=False)
    calls = []

    def loader(_: Path):
        calls.append("loader")
        raise AssertionError("model loader must not be called without authorization")

    with pytest.raises(RuntimeError, match=AUTHORIZATION_FLAG.replace("--", "")):
        run_experiment(args, model_loader=loader)
    assert calls == []
    assert not args.output_dir.exists()
    assert not args.attempt_receipt.exists()
    assert not args.failure_receipt.exists()


def test_end_to_end_fake_run_and_package_replay(tmp_path: Path) -> None:
    args = _make_args(tmp_path)
    fake_model = _FakeModel()
    progress: list[dict] = []
    validation = run_experiment(
        args,
        model_loader=lambda _: (fake_model, _fake_processor),
        state_converter=lambda state: state,
        input_converter=lambda array: array,
        model_directory_validator=_fake_directory_validator,
        progress=progress.append,
    )

    assert validation["valid"] is True
    assert validation["group_count"] == 26
    assert validation["cell_count"] == 9
    assert validation["replication_opened"] is False
    assert len(progress) == 26
    assert args.output_dir.is_dir()
    assert args.attempt_receipt.is_file()
    assert not args.failure_receipt.exists()
    assert {
        path.name for path in args.output_dir.iterdir() if path.is_file()
    } == set(PACKAGE_ROLES.values())

    manifest = json.loads(
        (args.output_dir / PACKAGE_ROLES["manifest"]).read_text(encoding="utf-8")
    )
    assert manifest["complete"] is True
    assert manifest["atomic_publish"] is True
    assert manifest["manifest_written_last"] is True
    assert manifest["authorization_consumed"] is True
    assert manifest["replication_opened"] is False
    assert manifest["retry_under_same_protocol_authorized"] is False

    group_rows = [
        json.loads(line)
        for line in (
            args.output_dir / PACKAGE_ROLES["group_metric_vectors"]
        )
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(group_rows) == 26
    for row in group_rows:
        assert row["vectors"]["final"]["24"] != ["1"] * 4
        assert len(row["vectors"]["final"]) == 11
        assert len(row["vectors"]["penultimate"]["24"]) == 4
    all_text = "".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in args.output_dir.iterdir()
        if path.is_file()
    )
    assert "Monday is the same weekday as" not in all_text

    replayed = validate_package(
        package_dir=args.output_dir,
        protocol_path=PROTOCOL_FILE,
        repo_root=ROOT,
    )
    assert replayed["valid"] is True
    assert replayed["package_id"] == validation["package_id"]

    # Tamper with the G4 result and rehash the manifest: deterministic replay rejects it.
    g4_path = args.output_dir / PACKAGE_ROLES["g4_result"]
    g4_payload = json.loads(g4_path.read_text(encoding="utf-8"))
    g4_payload["candidate"]["evaluation"]["macro_error"] += 0.25
    g4_path.write_text(
        json.dumps(g4_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest["artifacts"]["g4_result"]["sha256"] = hashlib.sha256(
        g4_path.read_bytes()
    ).hexdigest()
    manifest["artifacts"]["g4_result"]["size_bytes"] = g4_path.stat().st_size
    (args.output_dir / PACKAGE_ROLES["manifest"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="G4 deterministic replay disagrees"):
        validate_package(
            package_dir=args.output_dir,
            protocol_path=PROTOCOL_FILE,
            repo_root=ROOT,
        )


def test_existing_output_is_refused_and_failure_is_preserved(tmp_path: Path) -> None:
    args = _make_args(tmp_path)
    run_experiment(
        args,
        model_loader=lambda _: (_FakeModel(), _fake_processor),
        state_converter=lambda state: state,
        input_converter=lambda array: array,
        model_directory_validator=_fake_directory_validator,
    )
    with pytest.raises(FileExistsError, match="already exists"):
        run_experiment(
            args,
            model_loader=lambda _: (_FakeModel(), _fake_processor),
            state_converter=lambda state: state,
            input_converter=lambda array: array,
            model_directory_validator=_fake_directory_validator,
        )

    failure_args = _make_args(tmp_path / "second-run")
    class _BrokenModel:
        language_model = staticmethod(
            lambda *a, **k: (_ for _ in ()).throw(
                RuntimeError("synthetic forward failure")
            )
        )

    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        run_experiment(
            failure_args,
            model_loader=lambda _: (_BrokenModel(), _fake_processor),
            state_converter=lambda state: state,
            input_converter=lambda array: array,
            model_directory_validator=_fake_directory_validator,
        )
    assert failure_args.attempt_receipt.is_file()
    assert failure_args.failure_receipt.is_file()
    assert not failure_args.output_dir.exists()
    failure = json.loads(failure_args.failure_receipt.read_text(encoding="utf-8"))
    assert failure["authorization_consumed"] is True
    assert failure["atomic_package_published"] is False
    assert failure["error_type"] == "RuntimeError"
    assert failure["error_message"] == "synthetic forward failure"
