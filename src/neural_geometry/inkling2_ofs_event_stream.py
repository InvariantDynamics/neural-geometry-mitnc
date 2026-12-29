"""Bounded-queue OFS JetStream event stream for Inkling-2 tap observations.

Emits one typed, payload-free ``INKLING2_TAP_VISIT_AGGREGATE`` event per
layer visit through a bounded queue to a background publisher. The subject and
stream naming mirror ``ofs_runtime.publisher``:

- subject: ``ofs.{environmentId}.{tenantId}.events.{eventType.lower()}``
- stream: ``OFS_{ENVIRONMENT}_{TENANT}`` (uppercased, ``-`` -> ``_``)
- message id header: ``Nats-Msg-Id: <eventId>``

Backpressure is explicit: if the bounded queue stays full for the configured
timeout, the capture aborts fail-closed (no event is silently dropped).

The module never imports ``nats``, ``mlx`` or ``omlx`` at import time.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from neural_geometry.inkling2_experiment_runner import (
    canonical_json_sha256,
    utc_now,
)

EVENT_SCHEMA_VERSION = "sno.inkling2_tap_visit_event.v1"
RECEIPT_SCHEMA_VERSION = "sno.inkling2_ofs_stream_receipt.v1"
EVENT_TYPE = "INKLING2_TAP_VISIT_AGGREGATE"
BACKPRESSURE_POLICY = "ABORT_CAPTURE_FAIL_CLOSED"
DEFAULT_MAX_QUEUE_SIZE = 64
DEFAULT_BACKPRESSURE_TIMEOUT_SECONDS = 5.0
DEFAULT_PUBLISH_RETRY_ATTEMPTS = 3
DEFAULT_PUBLISH_RETRY_BACKOFF_SECONDS = (1.0, 2.0, 4.0)
MAX_EVENT_BYTES = 64 * 1024
RECORD_EVENT_KEYS = frozenset(
    {
        "schemaVersion",
        "eventId",
        "eventType",
        "environmentId",
        "tenantId",
        "occurredAt",
        "producer",
        "sequence",
        "previousEventId",
        "group",
        "visit",
        "payload",
    }
)
FORBIDDEN_EVENT_MARKERS = (
    "prompt_text",
    ".safetensors",
    "raw_hidden_states",
    "raw_logits",
    "model_weights",
    "hidden_state",
    "activations",
    "logits",
    "embeddings",
    "token_ids",
    "top_tokens",
    "spline_weights",
    "state_dict",
    "model_output",
)


class TapEventBackpressureError(RuntimeError):
    """Raised when the bounded tap-event queue cannot accept an event in time."""


class TapEventPublishError(RuntimeError):
    """Raised when the background OFS JetStream publisher fails."""


class TapEventContractError(ValueError):
    """Raised when a tap event violates the typed event contract."""


def ofs_stream_name(environment_id: str, tenant_id: str) -> str:
    """Return the tenant-scoped JetStream stream name (mirrors ofs-runtime)."""
    return f"OFS_{environment_id}_{tenant_id}".upper().replace("-", "_")


def ofs_stream_subject(environment_id: str, tenant_id: str) -> str:
    """Return the subject family owned by the tenant-scoped stream."""
    return f"ofs.{environment_id}.{tenant_id}.events.>"


def ofs_event_subject(event: Mapping[str, Any]) -> str:
    """Return the exact NATS subject for one tap event."""
    return (
        f"ofs.{event['environmentId']}.{event['tenantId']}."
        f"events.{str(event['eventType']).lower()}"
    )


def canonical_event_bytes(event: Mapping[str, Any]) -> bytes:
    """Serialize one event deterministically (sorted keys, compact JSON)."""
    return json.dumps(
        event, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_payload_sha256(event: Mapping[str, Any]) -> str:
    return canonical_json_sha256(event["payload"])


def compute_event_chain_sha256(event_ids: Sequence[str], payload_sha256s: Sequence[str]) -> str:
    """Compute the ordered event-chain SHA-256 over ``eventId:payloadSha256`` lines."""
    if len(event_ids) != len(payload_sha256s):
        raise ValueError("event ids and payload digests must have equal length")
    text = "\n".join(
        f"{event_id}:{payload_sha}"
        for event_id, payload_sha in zip(event_ids, payload_sha256s)
    )
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_tap_visit_event(event: Any) -> bytes:
    """Validate one tap event and return its canonical bytes."""
    if not isinstance(event, Mapping):
        raise TapEventContractError("tap event must be an object")
    keys = set(event)
    if keys != set(RECORD_EVENT_KEYS):
        missing = sorted(RECORD_EVENT_KEYS - keys)
        extra = sorted(keys - RECORD_EVENT_KEYS)
        raise TapEventContractError(
            f"tap event keys drifted: missing={missing} extra={extra}"
        )
    if event.get("schemaVersion") != EVENT_SCHEMA_VERSION:
        raise TapEventContractError("tap event schemaVersion drifted")
    if event.get("eventType") != EVENT_TYPE:
        raise TapEventContractError("tap event eventType drifted")
    if not isinstance(event.get("eventId"), str) or not event["eventId"]:
        raise TapEventContractError("tap event eventId is required")
    if not isinstance(event.get("environmentId"), str) or not event["environmentId"]:
        raise TapEventContractError("tap event environmentId is required")
    if not isinstance(event.get("tenantId"), str) or not event["tenantId"]:
        raise TapEventContractError("tap event tenantId is required")
    if not isinstance(event.get("occurredAt"), str) or not event["occurredAt"]:
        raise TapEventContractError("tap event occurredAt is required")
    sequence = event.get("sequence")
    if (
        not isinstance(sequence, Mapping)
        or set(sequence) != {"index", "total"}
        or not isinstance(sequence.get("index"), int)
        or isinstance(sequence.get("index"), bool)
        or not isinstance(sequence.get("total"), int)
        or isinstance(sequence.get("total"), bool)
        or sequence["index"] < 1
        or sequence["total"] < 1
        or sequence["index"] > sequence["total"]
    ):
        raise TapEventContractError("tap event sequence is invalid")
    if event.get("previousEventId") is not None and (
        not isinstance(event["previousEventId"], str)
        or not event["previousEventId"]
    ):
        raise TapEventContractError("tap event previousEventId is invalid")
    if not isinstance(event.get("producer"), Mapping):
        raise TapEventContractError("tap event producer is required")
    group = event.get("group")
    if (
        not isinstance(group, Mapping)
        or not isinstance(group.get("groupId"), str)
        or not group["groupId"]
        or not isinstance(group.get("role"), str)
        or not group["role"]
        or not isinstance(group.get("promptIndex"), int)
        or isinstance(group.get("promptIndex"), bool)
        or group["promptIndex"] < 0
    ):
        raise TapEventContractError("tap event group is invalid")
    visit = event.get("visit")
    if (
        not isinstance(visit, Mapping)
        or not isinstance(visit.get("visitIndex"), int)
        or isinstance(visit.get("visitIndex"), bool)
        or not (0 <= visit["visitIndex"] < 48)
        or not isinstance(visit.get("layerIndex"), int)
        or isinstance(visit.get("layerIndex"), bool)
        or not (0 <= visit["layerIndex"] < 24)
        or not isinstance(visit.get("loopPass"), int)
        or isinstance(visit.get("loopPass"), bool)
        or not (0 <= visit["loopPass"] <= 2)
        or not isinstance(visit.get("slidingWindow"), bool)
    ):
        raise TapEventContractError("tap event visit is invalid")
    payload = event.get("payload")
    if not isinstance(payload, Mapping) or payload.get("kind") != EVENT_TYPE:
        raise TapEventContractError(
            "tap event payload.kind must equal eventType"
        )
    raw = canonical_event_bytes(event)
    if len(raw) > MAX_EVENT_BYTES:
        raise TapEventContractError(
            f"tap event exceeds {MAX_EVENT_BYTES} bytes: {len(raw)}"
        )
    lowered = raw.decode("utf-8").lower()
    for marker in FORBIDDEN_EVENT_MARKERS:
        if marker in lowered:
            raise TapEventContractError(
                f"tap event contains forbidden raw payload marker {marker!r}"
            )
    return raw


def build_tap_visit_event(
    *,
    event_id: str,
    environment_id: str,
    tenant_id: str,
    producer: Mapping[str, Any],
    sequence_index: int,
    sequence_total: int,
    previous_event_id: str | None,
    group_id: str,
    role: str,
    prompt_index: int,
    visit_index: int,
    layer_index: int,
    loop_pass: int,
    sliding_window: bool,
    payload: Mapping[str, Any],
    occurred_at: str | None = None,
) -> dict[str, Any]:
    """Build one typed ``INKLING2_TAP_VISIT_AGGREGATE`` event."""
    return {
        "schemaVersion": EVENT_SCHEMA_VERSION,
        "eventId": str(event_id),
        "eventType": EVENT_TYPE,
        "environmentId": str(environment_id),
        "tenantId": str(tenant_id),
        "occurredAt": occurred_at or utc_now(),
        "producer": dict(producer),
        "sequence": {"index": int(sequence_index), "total": int(sequence_total)},
        "previousEventId": previous_event_id,
        "group": {
            "groupId": str(group_id),
            "role": str(role),
            "promptIndex": int(prompt_index),
        },
        "visit": {
            "visitIndex": int(visit_index),
            "layerIndex": int(layer_index),
            "loopPass": int(loop_pass),
            "slidingWindow": bool(sliding_window),
        },
        "payload": dict(payload),
    }


class OfsJetStreamTapPublisher:
    """Bounded-queue background publisher for OFS JetStream tap events."""

    def __init__(
        self,
        *,
        environment_id: str,
        tenant_id: str,
        expected_event_count: int,
        transport: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
        nats_url: str | None = None,
        max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE,
        backpressure_timeout_seconds: float = DEFAULT_BACKPRESSURE_TIMEOUT_SECONDS,
        retry_attempts: int = DEFAULT_PUBLISH_RETRY_ATTEMPTS,
        retry_backoff_seconds: Sequence[float] = DEFAULT_PUBLISH_RETRY_BACKOFF_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not environment_id or not tenant_id:
            raise ValueError("OFS stream requires environment_id and tenant_id")
        if int(expected_event_count) < 1:
            raise ValueError("OFS stream expected_event_count must be positive")
        if int(max_queue_size) < 1:
            raise ValueError("OFS stream max_queue_size must be positive")
        if float(backpressure_timeout_seconds) < 0.0:
            raise ValueError("OFS stream backpressure timeout must be non-negative")
        self.environment_id = str(environment_id)
        self.tenant_id = str(tenant_id)
        self.subject = ofs_event_subject(
            {
                "environmentId": self.environment_id,
                "tenantId": self.tenant_id,
                "eventType": EVENT_TYPE,
            }
        )
        self.stream_name = ofs_stream_name(self.environment_id, self.tenant_id)
        self.stream_subject = ofs_stream_subject(
            self.environment_id, self.tenant_id
        )
        self.expected_event_count = int(expected_event_count)
        self.max_queue_size = int(max_queue_size)
        self.backpressure_timeout_seconds = float(backpressure_timeout_seconds)
        self.retry_attempts = max(1, int(retry_attempts))
        self.retry_backoff_seconds = tuple(
            float(value) for value in retry_backoff_seconds
        )
        self._transport = transport
        self._nats_url = nats_url or ""
        self._clock = clock
        self._sleep = sleep
        self._queue: "queue.Queue[dict[str, Any] | None]" = queue.Queue(
            maxsize=self.max_queue_size
        )
        self._lock = threading.Lock()
        self._next_sequence = 1
        self._issued_count = 0
        self._acked_count = 0
        self._failed_count = 0
        self._first_stream_seq: int | None = None
        self._last_stream_seq: int | None = None
        self._first_event_id: str | None = None
        self._last_event_id: str | None = None
        self._event_ids: list[str] = []
        self._payload_digests: list[str] = []
        self._error: str | None = None
        self._published_event_ids: list[str] = []
        self._published_stream_seqs: list[int] = []
        self._stop = threading.Event()
        self._sentinel_sent = False
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name="ofs-jetstream-tap-publisher",
            daemon=True,
        )
        self._thread.start()

    # -- production -----------------------------------------------------
    def publish_visit_aggregate(
        self,
        *,
        producer: Mapping[str, Any],
        group_id: str,
        role: str,
        prompt_index: int,
        visit_index: int,
        layer_index: int,
        loop_pass: int,
        sliding_window: bool,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Build, validate, and enqueue one visit-aggregate event."""
        with self._lock:
            if self._error is not None:
                raise TapEventPublishError(
                    f"OFS tap event publisher failed: {self._error}"
                )
            sequence_index = self._next_sequence
            if sequence_index > self.expected_event_count:
                raise TapEventContractError(
                    "OFS tap event sequence exceeded expected_event_count"
                )
            event_id = str(uuid.uuid4())
            previous_event_id = self._last_event_id
            event = build_tap_visit_event(
                event_id=event_id,
                environment_id=self.environment_id,
                tenant_id=self.tenant_id,
                producer=producer,
                sequence_index=sequence_index,
                sequence_total=self.expected_event_count,
                previous_event_id=previous_event_id,
                group_id=group_id,
                role=role,
                prompt_index=prompt_index,
                visit_index=visit_index,
                layer_index=layer_index,
                loop_pass=loop_pass,
                sliding_window=sliding_window,
                payload=payload,
            )
            validate_tap_visit_event(event)
            payload_sha = canonical_payload_sha256(event)
            self._next_sequence += 1
            self._issued_count += 1
            self._last_event_id = event_id
            self._event_ids.append(event_id)
            self._payload_digests.append(payload_sha)
            if self._first_event_id is None:
                self._first_event_id = event_id
        try:
            self._queue.put(event, timeout=self.backpressure_timeout_seconds)
        except queue.Full as error:
            with self._lock:
                self._failed_count += 1
                if self._error is None:
                    self._error = "STREAM_BACKPRESSURE"
            raise TapEventBackpressureError(
                "OFS tap event queue stayed full for "
                f"{self.backpressure_timeout_seconds}s; aborting capture fail-closed"
            ) from error
        return event

    # -- background worker ---------------------------------------------
    def _run(self) -> None:
        connection = None
        loop = None
        jetstream = None
        try:
            if self._transport is None:
                import asyncio

                import nats  # lazy: never at module import time

                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                connection = loop.run_until_complete(
                    nats.connect(self._nats_url or "nats://127.0.0.1:4222")
                )
                jetstream = connection.jetstream()
            while True:
                try:
                    event = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._stop.is_set():
                        break
                    continue
                if event is None:
                    break
                if self._error is not None:
                    with self._lock:
                        self._failed_count += 1
                    continue
                try:
                    if self._transport is not None:
                        ack = self._deliver_via_transport(event)
                    else:
                        ack = loop.run_until_complete(
                            self._deliver_via_jetstream(jetstream, event)
                        )
                except Exception as error:  # noqa: BLE001
                    with self._lock:
                        self._failed_count += 1
                        if self._error is None:
                            self._error = f"STREAM_PUBLISH_FAILED:{type(error).__name__}"
                    continue
                with self._lock:
                    self._acked_count += 1
                    self._published_event_ids.append(str(event["eventId"]))
                    stream_seq = ack.get("seq") if isinstance(ack, Mapping) else None
                    if isinstance(stream_seq, int) and not isinstance(stream_seq, bool):
                        self._published_stream_seqs.append(stream_seq)
                        if self._first_stream_seq is None:
                            self._first_stream_seq = stream_seq
                        self._last_stream_seq = max(self._last_stream_seq or stream_seq, stream_seq)
        except Exception as error:  # noqa: BLE001
            with self._lock:
                if self._error is None:
                    self._error = f"STREAM_CONNECT_FAILED:{type(error).__name__}"
        finally:
            if connection is not None and loop is not None:
                try:
                    loop.run_until_complete(connection.close())
                except Exception:  # noqa: BLE001
                    pass
            if loop is not None:
                try:
                    loop.close()
                except Exception:  # noqa: BLE001
                    pass

    def _deliver_via_transport(self, event: dict[str, Any]) -> Mapping[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.retry_attempts):
            try:
                result = self._transport(event)  # type: ignore[misc]
                return result if isinstance(result, Mapping) else {}
            except Exception as error:  # noqa: BLE001
                last_error = error
                if attempt + 1 < self.retry_attempts:
                    delay = self.retry_backoff_seconds[
                        min(attempt, len(self.retry_backoff_seconds) - 1)
                    ] if self.retry_backoff_seconds else 0.0
                    self._sleep(delay)
        raise last_error if last_error is not None else RuntimeError("transport failed")

    async def _deliver_via_jetstream(self, jetstream: Any, event: dict[str, Any]) -> Mapping[str, Any]:
        import asyncio

        last_error: Exception | None = None
        for attempt in range(self.retry_attempts):
            try:
                ack = await jetstream.publish(
                    ofs_event_subject(event),
                    canonical_event_bytes(event),
                    headers={"Nats-Msg-Id": str(event["eventId"])},
                )
                return {"seq": getattr(ack, "seq", None), "stream": getattr(ack, "stream", None)}
            except Exception as error:  # noqa: BLE001
                last_error = error
                if attempt + 1 < self.retry_attempts:
                    delay = self.retry_backoff_seconds[
                        min(attempt, len(self.retry_backoff_seconds) - 1)
                    ] if self.retry_backoff_seconds else 0.0
                    await asyncio.sleep(delay)
        raise last_error if last_error is not None else RuntimeError("jetstream publish failed")

    # -- lifecycle ------------------------------------------------------
    def receipt(self) -> dict[str, Any]:
        with self._lock:
            chain = (
                compute_event_chain_sha256(self._event_ids, self._payload_digests)
                if self._event_ids
                else ""
            )
            return {
                "schema_version": RECEIPT_SCHEMA_VERSION,
                "enabled": True,
                "event_type": EVENT_TYPE,
                "environment_id": self.environment_id,
                "tenant_id": self.tenant_id,
                "subject": self.subject,
                "stream_name": self.stream_name,
                "stream_subject": self.stream_subject,
                "max_queue_size": self.max_queue_size,
                "backpressure_timeout_seconds": self.backpressure_timeout_seconds,
                "backpressure_policy": BACKPRESSURE_POLICY,
                "publish_retry_attempts": self.retry_attempts,
                "publish_retry_backoff_seconds": list(self.retry_backoff_seconds),
                "require_jetstream_ack": True,
                "expected_event_count": self.expected_event_count,
                "issued_count": self._issued_count,
                "published_count": self._acked_count,
                "acked_count": self._acked_count,
                "failed_count": self._failed_count,
                "first_stream_seq": self._first_stream_seq,
                "last_stream_seq": self._last_stream_seq,
                "first_event_id": self._first_event_id,
                "last_event_id": self._last_event_id,
                "event_chain_sha256": chain,
                "error": self._error,
                "complete": bool(
                    self._error is None
                    and self._acked_count == self.expected_event_count
                    and self._failed_count == 0
                ),
            }

    def close(self, *, timeout: float = 30.0) -> dict[str, Any]:
        """Drain the queue, join the publisher, and return a validated receipt."""
        if self._closed:
            return self.receipt()
        self._stop.set()
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            with self._lock:
                if self._error is None:
                    self._error = "STREAM_DRAIN_TIMEOUT"
        self._thread.join(timeout=timeout)
        self._closed = True
        if self._thread.is_alive():
            with self._lock:
                if self._error is None:
                    self._error = "STREAM_DRAIN_TIMEOUT"
            raise TapEventPublishError("OFS tap event publisher did not drain in time")
        receipt = self.receipt()
        if self._error is not None:
            raise TapEventPublishError(
                f"OFS tap event publisher failed: {self._error}"
            )
        if self._acked_count != self.expected_event_count:
            raise TapEventPublishError(
                "OFS tap event publisher delivered "
                f"{self._acked_count}/{self.expected_event_count} events"
            )
        return receipt

    # -- test / introspection helpers ---------------------------------
    @property
    def failure(self) -> str | None:
        return self._error
