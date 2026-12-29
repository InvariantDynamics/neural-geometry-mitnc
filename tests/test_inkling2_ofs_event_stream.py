from __future__ import annotations

import copy
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from neural_geometry.inkling2_ofs_event_stream import (
    EVENT_SCHEMA_VERSION,
    EVENT_TYPE,
    MAX_EVENT_BYTES,
    RECEIPT_SCHEMA_VERSION,
    TapEventBackpressureError,
    TapEventContractError,
    TapEventPublishError,
    OfsJetStreamTapPublisher,
    build_tap_visit_event,
    canonical_event_bytes,
    canonical_payload_sha256,
    compute_event_chain_sha256,
    ofs_event_subject,
    ofs_stream_name,
    ofs_stream_subject,
    validate_tap_visit_event,
)


ROOT = Path(__file__).resolve().parents[1]


def _payload(visit_index: int = 0) -> dict:
    return {
        "kind": EVENT_TYPE,
        "attentionHeads": {
            "topHeadIndex": 1,
            "topHeadGatedOutputNormMean": 1.0,
            "topHeads": [],
        },
        "expertContribution": {"uniqueExpertCount": 8, "topExperts": []},
        "attentionRows": {
            "measuredHeadCount": 24,
            "abstainedHeadIndices": [],
            "equivalenceMaxAbsoluteDifference": 0.0,
        },
        "mlpNeurons": {
            "activeNeuronCount": 10,
            "activationEntropyNats": 1.0,
            "topNeurons": [],
        },
    }


def _producer() -> dict:
    return {
        "system": "neural-geometry",
        "protocolId": "neural_geometry_inkling2_module_tap_capture_protocol_v4",
        "protocolCanonicalSha256": "0" * 64,
        "oneShotRunId": "pythia410m-inkling2-mini-module-tap-capture-20261228-v4",
        "packageAttemptId": "attempt-v4",
    }


def _event(**overrides):
    values = {
        "event_id": "2f7b0f0e-2d9d-4c8a-9b0e-6b1a7b2e1e11",
        "environment_id": "local",
        "tenant_id": "default",
        "producer": _producer(),
        "sequence_index": 1,
        "sequence_total": 768,
        "previous_event_id": None,
        "group_id": "long_context_compass_cycle_v0",
        "role": "long_context_positive",
        "prompt_index": 0,
        "visit_index": 0,
        "layer_index": 0,
        "loop_pass": 0,
        "sliding_window": True,
        "payload": _payload(),
        "occurred_at": "2026-12-28T00:00:00Z",
    }
    values.update(overrides)
    return build_tap_visit_event(**values)


def test_ofs_naming_matches_ofs_runtime() -> None:
    assert ofs_stream_name("prod", "tenant-1") == "OFS_PROD_TENANT_1"
    assert ofs_stream_subject("prod", "tenant-1") == "ofs.prod.tenant-1.events.>"
    assert (
        ofs_event_subject(
            {
                "environmentId": "prod",
                "tenantId": "tenant-1",
                "eventType": EVENT_TYPE,
            }
        )
        == "ofs.prod.tenant-1.events.inkling2_tap_visit_aggregate"
    )


def test_build_and_validate_event() -> None:
    event = _event()
    raw = validate_tap_visit_event(event)
    assert raw == canonical_event_bytes(event)
    assert event["schemaVersion"] == EVENT_SCHEMA_VERSION
    assert event["eventType"] == EVENT_TYPE
    assert event["payload"]["kind"] == EVENT_TYPE

    bad_kind = copy.deepcopy(event)
    bad_kind["payload"]["kind"] = "SOMETHING_ELSE"
    with pytest.raises(TapEventContractError, match="payload.kind"):
        validate_tap_visit_event(bad_kind)

    bad_marker = copy.deepcopy(event)
    bad_marker["payload"]["attentionHeads"]["note"] = "prompt_text"
    with pytest.raises(TapEventContractError, match="forbidden raw payload marker"):
        validate_tap_visit_event(bad_marker)

    oversized = copy.deepcopy(event)
    oversized["payload"]["blob"] = "x" * MAX_EVENT_BYTES
    with pytest.raises(TapEventContractError, match="exceeds"):
        validate_tap_visit_event(oversized)

    extra = copy.deepcopy(event)
    extra["unexpected"] = True
    with pytest.raises(TapEventContractError, match="keys drifted"):
        validate_tap_visit_event(extra)

    bad_sequence = copy.deepcopy(event)
    bad_sequence["sequence"]["index"] = 2
    bad_sequence["sequence"]["total"] = 1
    with pytest.raises(TapEventContractError, match="sequence is invalid"):
        validate_tap_visit_event(bad_sequence)


def test_publisher_streams_ordered_events_and_receipt() -> None:
    delivered: list[dict] = []

    def transport(event: dict) -> dict:
        delivered.append(event)
        return {"seq": len(delivered)}

    publisher = OfsJetStreamTapPublisher(
        environment_id="local",
        tenant_id="default",
        expected_event_count=4,
        transport=transport,
        max_queue_size=8,
        backpressure_timeout_seconds=1.0,
        retry_backoff_seconds=(0.0, 0.0, 0.0),
    )
    for visit in range(4):
        publisher.publish_visit_aggregate(
            producer=_producer(),
            group_id="long_context_compass_cycle_v0",
            role="long_context_positive",
            prompt_index=0,
            visit_index=visit,
            layer_index=visit,
            loop_pass=0,
            sliding_window=True,
            payload=_payload(visit),
        )
    receipt = publisher.close(timeout=10.0)
    assert receipt["schema_version"] == RECEIPT_SCHEMA_VERSION
    assert receipt["complete"] is True
    assert receipt["acked_count"] == 4
    assert receipt["published_count"] == 4
    assert receipt["failed_count"] == 0
    assert receipt["first_stream_seq"] == 1
    assert receipt["last_stream_seq"] == 4
    assert receipt["subject"] == "ofs.local.default.events.inkling2_tap_visit_aggregate"
    assert receipt["stream_name"] == "OFS_LOCAL_DEFAULT"
    assert receipt["max_queue_size"] == 8
    assert receipt["backpressure_policy"] == "ABORT_CAPTURE_FAIL_CLOSED"

    assert [event["visit"]["visitIndex"] for event in delivered] == [0, 1, 2, 3]
    assert [event["sequence"]["index"] for event in delivered] == [1, 2, 3, 4]
    assert delivered[0]["previousEventId"] is None
    assert delivered[1]["previousEventId"] == delivered[0]["eventId"]
    assert delivered[3]["previousEventId"] == delivered[2]["eventId"]
    expected_chain = compute_event_chain_sha256(
        [event["eventId"] for event in delivered],
        [canonical_payload_sha256(event) for event in delivered],
    )
    assert receipt["event_chain_sha256"] == expected_chain


def test_backpressure_aborts_fail_closed() -> None:
    started = threading.Event()
    release = threading.Event()

    def transport(event: dict) -> dict:
        started.set()
        release.wait(timeout=10.0)
        return {"seq": 1}

    publisher = OfsJetStreamTapPublisher(
        environment_id="local",
        tenant_id="default",
        expected_event_count=4,
        transport=transport,
        max_queue_size=1,
        backpressure_timeout_seconds=0.1,
        retry_backoff_seconds=(0.0, 0.0, 0.0),
    )
    try:
        publisher.publish_visit_aggregate(
            producer=_producer(), group_id="g", role="r", prompt_index=0,
            visit_index=0, layer_index=0, loop_pass=0, sliding_window=True,
            payload=_payload(0),
        )
        assert started.wait(timeout=5.0)
        publisher.publish_visit_aggregate(
            producer=_producer(), group_id="g", role="r", prompt_index=0,
            visit_index=1, layer_index=1, loop_pass=0, sliding_window=True,
            payload=_payload(1),
        )
        with pytest.raises(TapEventBackpressureError, match="queue stayed full"):
            publisher.publish_visit_aggregate(
                producer=_producer(), group_id="g", role="r", prompt_index=0,
                visit_index=2, layer_index=2, loop_pass=0, sliding_window=True,
                payload=_payload(2),
            )
        assert publisher.failure == "STREAM_BACKPRESSURE"
    finally:
        release.set()
        with pytest.raises(TapEventPublishError):
            publisher.close(timeout=5.0)


def test_transport_retry_then_success() -> None:
    calls = {"n": 0}

    def flaky_transport(event: dict) -> dict:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("transient")
        return {"seq": 7}

    publisher = OfsJetStreamTapPublisher(
        environment_id="local",
        tenant_id="default",
        expected_event_count=1,
        transport=flaky_transport,
        retry_attempts=3,
        retry_backoff_seconds=(0.0, 0.0, 0.0),
    )
    publisher.publish_visit_aggregate(
        producer=_producer(), group_id="g", role="r", prompt_index=0,
        visit_index=0, layer_index=0, loop_pass=0, sliding_window=True,
        payload=_payload(0),
    )
    receipt = publisher.close(timeout=10.0)
    assert receipt["acked_count"] == 1
    assert receipt["first_stream_seq"] == 7
    assert calls["n"] == 3


def test_transport_failure_is_reported() -> None:
    def failing_transport(event: dict) -> dict:
        raise ConnectionError("permanent")

    publisher = OfsJetStreamTapPublisher(
        environment_id="local",
        tenant_id="default",
        expected_event_count=1,
        transport=failing_transport,
        retry_attempts=2,
        retry_backoff_seconds=(0.0, 0.0),
    )
    publisher.publish_visit_aggregate(
        producer=_producer(), group_id="g", role="r", prompt_index=0,
        visit_index=0, layer_index=0, loop_pass=0, sliding_window=True,
        payload=_payload(0),
    )
    with pytest.raises(TapEventPublishError, match="STREAM_PUBLISH_FAILED"):
        publisher.close(timeout=10.0)
    receipt = publisher.receipt()
    assert receipt["complete"] is False
    assert receipt["failed_count"] == 1


def test_module_imports_no_nats_mlx_or_omlx() -> None:
    code = (
        "import sys; "
        "import neural_geometry.inkling2_ofs_event_stream; "
        "assert 'nats' not in sys.modules; "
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
