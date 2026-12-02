# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Outbound burst handling on the control plane: a burst queued between two
IO iterations must be flushed by the next iteration, not one poll tick per
message. Real ZMQ sockets on loopback, no engine."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Iterator

import pytest

from vllm.v1.lwd_control.lwd_comm.lwd_control_plane import (
    LwdCloudControlPlane,
    LwdCloudControlPlaneSpec,
    LwdEdgeControlPlane,
    LwdEdgeControlPlaneSpec,
)
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer

_LWD_TEST_HOST = "127.0.0.1"
_PORT_BURST = 15674
_PORT_SPLIT = 15675
_LWD_WAIT_S = 15.0
# The one-head-per-iteration drain needed several poll ticks of 100 ms for a
# burst of N with no follow-up traffic (measured 560 ms for N=8); a full flush
# lands in the first iteration, a few ms on loopback.
_LWD_BURST_DEADLINE_S = 0.35
# The edge IO thread is parked inside inbound dispatch for at least this long
# after the engine queued its payload, so the whole wait is queue time.
_LWD_QUEUE_WAIT_S = 0.02
_LWD_PERF_LOGGER = "vllm.v1.lwd_control.lwd_comm.lwd_control_plane"


class _Recorder:
    def __init__(self) -> None:
        self.payloads: list[bytes] = []

    def on_peer_up(self, peer) -> None:
        return None

    def on_message(self, peer, payload: bytes) -> None:
        self.payloads.append(payload)

    def on_fatal(self, reason: str) -> None:
        raise AssertionError(reason)


class _ParkedRecorder(_Recorder):
    """Parks the IO thread inside its first dispatch until released."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def on_message(self, peer, payload: bytes) -> None:
        self.entered.set()
        assert self.release.wait(_LWD_WAIT_S)
        super().on_message(peer, payload)


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def control_plane_perf_log() -> Iterator[list[logging.LogRecord]]:
    """The LWD logger neither propagates nor defaults to INFO; read it directly."""
    log = logging.getLogger(_LWD_PERF_LOGGER)
    handler = _ListHandler()
    saved_level = log.level
    log.setLevel(logging.INFO)
    log.addHandler(handler)
    try:
        yield handler.records
    finally:
        log.removeHandler(handler)
        log.setLevel(saved_level)


def _wait_for(predicate, timeout_s: float = _LWD_WAIT_S) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail("condition not reached within the timeout")


def test_outbound_burst_is_flushed_by_the_next_iteration() -> None:
    recorder = _Recorder()
    cloud = LwdCloudControlPlane(
        LwdCloudControlPlaneSpec(
            instance_id=0,
            dp_rank=0,
            dp_size=1,
            bind_endpoint=f"tcp://{_LWD_TEST_HOST}:{_PORT_BURST}",
        )
    )
    edge = LwdEdgeControlPlane(
        LwdEdgeControlPlaneSpec(
            instance_id=0,
            dp_rank=0,
            dp_size=1,
            cloud_endpoints=(f"tcp://{_LWD_TEST_HOST}:{_PORT_BURST}",),
        )
    )
    try:
        sender = edge.start(recorder)
        cloud.start(recorder)
        _wait_for(lambda: len(edge._registered_peers._peers) == 1)

        payloads = [f"burst-{index}".encode() for index in range(8)]
        sent_at = time.monotonic()
        for payload in payloads:
            assert sender.send(LwdPeer(0, 0), payload)

        _wait_for(lambda: len(recorder.payloads) >= len(payloads))
        elapsed = time.monotonic() - sent_at

        assert recorder.payloads[: len(payloads)] == payloads, "per-peer order"
        assert elapsed < _LWD_BURST_DEADLINE_S, elapsed
    finally:
        edge.shutdown()
        cloud.shutdown()


def test_outbound_wait_is_split_at_the_io_thread_read(
    control_plane_perf_log: list[logging.LogRecord],
) -> None:
    """A payload the engine queues while the IO thread is busy elsewhere is
    reported as pickup_ms (engine -> IO thread), not as time on the wire, and
    its enqueue time is the one stamped into the frame."""
    cloud_recorder = _Recorder()
    edge_recorder = _ParkedRecorder()
    cloud = LwdCloudControlPlane(
        LwdCloudControlPlaneSpec(
            instance_id=0,
            dp_rank=0,
            dp_size=1,
            bind_endpoint=f"tcp://{_LWD_TEST_HOST}:{_PORT_SPLIT}",
        )
    )
    edge = LwdEdgeControlPlane(
        LwdEdgeControlPlaneSpec(
            instance_id=0,
            dp_rank=0,
            dp_size=1,
            cloud_endpoints=(f"tcp://{_LWD_TEST_HOST}:{_PORT_SPLIT}",),
        )
    )
    try:
        sender = edge.start(edge_recorder)
        cloud_sender = cloud.start(cloud_recorder)
        _wait_for(
            lambda: (
                len(edge._registered_peers._peers) == 1
                and len(cloud._registered_peers._peers) == 1
            )
        )

        cloud_sender.send(LwdPeer(0, 0), b"inbound")
        assert edge_recorder.entered.wait(_LWD_WAIT_S)
        assert sender.send(LwdPeer(0, 0), b"queued-during-dispatch")
        # Not synchronization: `release` parks the IO thread, so this only
        # fixes the queue wait at >= _LWD_QUEUE_WAIT_S by construction.
        time.sleep(_LWD_QUEUE_WAIT_S)
        edge_recorder.release.set()

        _wait_for(lambda: cloud_recorder.payloads == [b"queued-during-dispatch"])
        lines = [
            record.getMessage()
            for record in control_plane_perf_log
            if "[perf][ctrl][edge] outbound wait_ms" in record.getMessage()
        ]
        assert len(lines) == 1, lines
        fields = dict(re.findall(r"(\w+)=(-?[\d.]+)", lines[0]))
        wait_ms, pickup_ms, deliver_ms = (
            float(fields[name]) for name in ("wait_ms", "pickup_ms", "deliver_ms")
        )
        assert pickup_ms >= _LWD_QUEUE_WAIT_S * 1000.0, lines[0]
        assert deliver_ms < 10.0, lines[0]
        assert abs(wait_ms - pickup_ms - deliver_ms) < 0.5, lines[0]
    finally:
        edge.shutdown()
        cloud.shutdown()
