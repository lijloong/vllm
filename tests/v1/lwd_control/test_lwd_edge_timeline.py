# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Edge no-prefix timeline around the first cloud result: the IO-thread
receipt time travels with the c2e notify, the engine thread logs how long the
notify waited for an UNEMBED slot, and the first token closes the segment."""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from vllm.lwd_logger import lwd_logger
from vllm.v1.core.sched.output import LwdBatchType
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_scheduler import (
    LwdEdgeScheduler,
)
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LWD_NOT_FINISHED,
    LwdC2eNotify,
)

DP = 1
NONCE = 7


class _Capture(logging.Handler):
    def __init__(self, records: list[logging.LogRecord]) -> None:
        super().__init__(level=logging.INFO)
        self._records = records

    def emit(self, record: logging.LogRecord) -> None:
        self._records.append(record)


@pytest.fixture
def lwd_records() -> Iterator[list[logging.LogRecord]]:
    """``lwd_logger`` does not propagate to the root logger, so caplog cannot
    see it; capture on the logger itself for the duration of the test."""
    records: list[logging.LogRecord] = []
    handler = _Capture(records)
    previous_level = lwd_logger.level
    lwd_logger.setLevel(logging.INFO)
    lwd_logger.addHandler(handler)
    try:
        yield records
    finally:
        lwd_logger.removeHandler(handler)
        lwd_logger.setLevel(previous_level)


def _scheduler() -> LwdEdgeScheduler:
    scheduler = object.__new__(LwdEdgeScheduler)
    scheduler.requests = {}
    scheduler.vllm_config = None
    scheduler.lwd_on_tokens = None
    scheduler.lwd_on_finish = None
    scheduler.unembed_notify_queue = deque()
    return scheduler


def _request(request_id: str, embed_done_at: float) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        client_index=9,
        lwd_prefix_nonce=NONCE,
        is_finished=lambda: False,
        # Timeline anchor as _lwd_admit_and_notify leaves it; the READY
        # handshake consumes lwd_request_notify_sent_at, which is absent here.
        lwd_timeline_notify_at=embed_done_at - 0.010,
        lwd_embed_done_at=embed_done_at,
        append_output_token_ids=lambda tokens: None,
    )


def _notify(request_id: str, nonce: int = NONCE, down_seqno: int = 3) -> LwdC2eNotify:
    return LwdC2eNotify(
        hidden_num_elements=0,
        top_id_ths=[[]],
        num_accepted_tokens=[1],
        req_ids=[request_id],
        finish_reasons=[LWD_NOT_FINISHED],
        prefix_nonces=[nonce],
        down_seqno=down_seqno,
    )


def _messages(
    records: list[logging.LogRecord], event: str, request_id: str
) -> list[str]:
    return [
        record.getMessage()
        for record in records
        if f"{event} req={request_id} " in record.getMessage()
    ]


def test_first_c2e_logs_receipt_wait_and_first_token_closes_the_segment(
    lwd_records: list[logging.LogRecord],
) -> None:
    scheduler = _scheduler()
    embed_done_at = time.monotonic() - 0.070
    received_at = embed_done_at + 0.050
    request = _request("r", embed_done_at)
    scheduler.requests["r"] = request
    scheduler.unembed_notify_queue.append((DP, _notify("r"), received_at))

    output = scheduler._lwd_schedule_unembed()

    assert output.lwd_batch is not None
    assert output.lwd_batch.batch_type == LwdBatchType.LWD_UNEMBED
    assert request.lwd_first_c2e_received_at == received_at
    assert request.lwd_first_unembed_scheduled_at >= received_at
    (received,) = _messages(lwd_records, "c2e_received", "r")
    assert "down_seqno=3" in received
    assert "embed_done_to_c2e_ms=50.0" in received
    queue_wait = float(received.split("c2e_queue_wait_ms=")[1].split()[0])
    assert queue_wait >= 0.0

    outputs, finished = scheduler._lwd_deliver_unembed(_notify("r"), {"r": [42]})

    assert outputs[9][0].new_token_ids == [42]
    assert finished == {}
    (first_token,) = _messages(lwd_records, "first_token", "r")
    assert "c2e_to_first_token_ms=" in first_token
    assert "unembed_to_first_token_ms=" in first_token
    assert "embed_done_to_first_token_ms=" in first_token
    # The notify anchor survives the READY handshake, so the prefix path
    # keeps its notify-relative segments too (anchor = embed_done - 10 ms).
    notify_to_token = float(
        first_token.split("notify_to_first_token_ms=")[1].split()[0]
    )
    assert 60.0 <= notify_to_token < 1000.0
    assert request.lwd_first_c2e_received_at == received_at


def test_first_range_measures_from_the_surviving_notify_anchor(
    lwd_records: list[logging.LogRecord],
) -> None:
    now = time.monotonic()
    request = _request("prefix", now - 0.300)
    assert not hasattr(request, "lwd_request_notify_sent_at")

    LwdEdgeScheduler._lwd_log_first_range(request, now)
    LwdEdgeScheduler._lwd_log_first_range(request, now + 1.0)

    (first_range,) = _messages(lwd_records, "first_range", "prefix")
    assert "notify_to_first_range_ms=310.0" in first_range
    assert request.lwd_first_range_at == now


def test_only_the_first_current_generation_c2e_marks_receipt(
    lwd_records: list[logging.LogRecord],
) -> None:
    scheduler = _scheduler()
    now = time.monotonic()
    scheduler.requests["stale"] = _request("stale", now - 0.010)
    scheduler.requests["live"] = _request("live", now - 0.010)
    scheduler.unembed_notify_queue.extend(
        [
            (DP, _notify("stale", nonce=NONCE - 1), now),  # old generation
            (DP, _notify("live"), now),
            (DP, _notify("live", down_seqno=4), now),  # second token: no new mark
        ]
    )

    for _ in range(3):
        scheduler._lwd_schedule_unembed()

    assert (
        getattr(scheduler.requests["stale"], "lwd_first_c2e_received_at", None) is None
    )
    assert scheduler.requests["live"].lwd_first_c2e_received_at == now
    assert len(_messages(lwd_records, "c2e_received", "live")) == 1
    assert _messages(lwd_records, "c2e_received", "stale") == []


def test_delivering_without_a_prior_c2e_mark_keeps_timeline_fields_negative(
    lwd_records: list[logging.LogRecord],
) -> None:
    scheduler = _scheduler()
    scheduler.requests["r"] = _request("r", time.monotonic())

    outputs, _ = scheduler._lwd_deliver_unembed(_notify("r"), {"r": [1]})

    assert outputs[9][0].new_token_ids == [1]
    (first_token,) = _messages(lwd_records, "first_token", "r")
    assert "c2e_to_first_token_ms=-1.0" in first_token
    assert "unembed_to_first_token_ms=-1.0" in first_token
