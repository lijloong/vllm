# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``tools/lwd_probe_perf.py``: scoped event keys keep edge and cloud apart."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

TOOL = Path(__file__).resolve().parents[3] / "tools" / "lwd_probe_perf.py"


@pytest.fixture(scope="module")
def summarize_lines() -> Callable[[list[str]], dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("lwd_probe_perf", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.summarize_lines


def test_scoped_events_keep_edge_and_cloud_apart(
    summarize_lines: Callable[[list[str]], dict[str, Any]],
) -> None:
    result = summarize_lines(
        [
            "[LWD][perf][edge][direct] admitted req=a negotiation_ms=10.0",
            (
                "[LWD][perf][cloud] probe_consumed req=a cmd_wait_ms=10.0 "
                "probe_ms=0.1 hit_tokens=3584 responder=threaded"
            ),
            "[LWD][perf][cloud] admitted req=a add_queue_wait_ms=2.0",
            (
                "[LWD][perf][edge] first_token req=a notify_to_first_token_ms=100.0 "
                "embed_done_to_first_token_ms=-1.0"
            ),
            "[prefix] READY req=a notify_ready_ms=5.0",
        ]
    )

    assert set(result) == {
        "edge/direct/admitted",
        "cloud/admitted",
        "edge/first_token",
        "cloud/probe_consumed",
        "READY",
    }
    assert result["edge/direct/admitted"]["negotiation_ms"]["count"] == 1
    assert result["cloud/admitted"]["add_queue_wait_ms"]["max"] == 2.0
    assert result["cloud/probe_consumed"]["hit_tokens"]["max"] == 3584.0
    assert "embed_done_to_first_token_ms" not in result["edge/first_token"]
    assert result["edge/first_token"]["notify_to_first_token_ms"]["p50"] == 100.0
    assert result["READY"]["notify_ready_ms"]["p50"] == 5.0
