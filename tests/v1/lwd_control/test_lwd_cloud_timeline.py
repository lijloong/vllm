# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cloud no-prefix timeline: the first C2E of a request is logged when it
leaves the engine, so the gap from the DOWN carrier being appended
(``first_down``) to the control-plane send is measured, not inferred."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_engine import (
    LwdCloudEngineCoreMixin,
)
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LWD_NOT_FINISHED,
    LwdC2eNotify,
)


def _engine(requests: dict[str, SimpleNamespace]) -> LwdCloudEngineCoreMixin:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine.scheduler = SimpleNamespace(requests=requests)
    return engine


def _notify(request_id: str, down_seqno: int) -> LwdC2eNotify:
    return LwdC2eNotify(
        hidden_num_elements=0,
        top_id_ths=[[]],
        num_accepted_tokens=[1],
        req_ids=[request_id],
        finish_reasons=[LWD_NOT_FINISHED],
        down_seqno=down_seqno,
    )


def test_c2e_sent_logs_the_flush_gap_once_per_request(
    lwd_records: list[logging.LogRecord],
) -> None:
    now = time.monotonic()
    request = SimpleNamespace(lwd_first_down_at=now - 0.030)
    engine = _engine({"r": request})

    engine._lwd_log_c2e_sent(_notify("r", 7), 0.002)
    engine._lwd_log_c2e_sent(_notify("r", 8), 0.020)  # decode token: not a first

    (sent,) = [
        record.getMessage()
        for record in lwd_records
        if "c2e_sent req=r " in record.getMessage()
    ]
    assert "down_seqno=7" in sent
    flush_gap = float(sent.split("first_down_to_c2e_sent_ms=")[1].split()[0])
    assert 30.0 <= flush_gap < 100.0
    assert "c2e_send_ms=2.0" in sent
    assert request.lwd_first_c2e_sent_at >= now


def test_c2e_sent_skips_requests_the_engine_does_not_know(
    lwd_records: list[logging.LogRecord],
) -> None:
    engine = _engine({})

    engine._lwd_log_c2e_sent(_notify("gone", 7), 0.0)

    assert not [record for record in lwd_records if "c2e_sent" in record.getMessage()]
