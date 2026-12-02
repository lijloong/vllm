# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Outbound burst handling on the control plane: a burst queued between two
IO iterations must be flushed by the next iteration, not one poll tick per
message. Real ZMQ sockets on loopback, no engine."""

from __future__ import annotations

import time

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
_LWD_WAIT_S = 15.0
# The one-head-per-iteration drain needed several poll ticks of 100 ms for a
# burst of N with no follow-up traffic (measured 560 ms for N=8); a full flush
# lands in the first iteration, a few ms on loopback.
_LWD_BURST_DEADLINE_S = 0.35


class _Recorder:
    def __init__(self) -> None:
        self.payloads: list[bytes] = []

    def on_peer_up(self, peer) -> None:
        return None

    def on_message(self, peer, payload: bytes) -> None:
        self.payloads.append(payload)

    def on_fatal(self, reason: str) -> None:
        raise AssertionError(reason)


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
