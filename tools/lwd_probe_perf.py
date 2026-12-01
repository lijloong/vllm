# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize numeric LWD probe and admission timing fields from logs."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_EVENT_RE = re.compile(r"\]\s+([A-Za-z_][A-Za-z0-9_]*)\s")
_SCOPED_EVENT_RE = re.compile(r"\[perf\]((?:\[[^\]]+\])*)\s+([A-Za-z_][A-Za-z0-9_]*)\s")
_TAG_RE = re.compile(r"\[([^\]]+)\]")
_METRIC_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:_ms|_bytes|_count|_total|_retries|_tokens))"
    r"=(-?\d+(?:\.\d+)?)\b"
)


def _percentile(values: list[float], percentile: float) -> float:
    index = max(0, math.ceil(percentile * len(values)) - 1)
    return values[index]


def _event_key(line: str) -> str | None:
    """Event key of a log line.

    ``[LWD][perf][edge][direct] probe_batch`` keys as ``edge/direct/probe_batch``
    so the edge and cloud ``admitted`` events stay apart; lines without a
    ``[perf]`` tag keep their bare event name.
    """
    scoped = _SCOPED_EVENT_RE.search(line)
    if scoped is not None:
        scope = "/".join(_TAG_RE.findall(scoped.group(1)))
        return f"{scope}/{scoped.group(2)}" if scope else scoped.group(2)
    plain = _EVENT_RE.search(line)
    return plain.group(1) if plain is not None else None


def summarize_lines(lines: Iterable[str]) -> dict[str, Any]:
    samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    for line in lines:
        event = _event_key(line)
        if event is None:
            continue
        for name, raw_value in _METRIC_RE.findall(line):
            value = float(raw_value)
            if value >= 0:
                samples[(event, name)].append(value)

    result: dict[str, Any] = {}
    for (event, name), values in sorted(samples.items()):
        values.sort()
        result.setdefault(event, {})[name] = {
            "count": len(values),
            "mean": math.fsum(values) / len(values),
            "p50": _percentile(values, 0.50),
            "p95": _percentile(values, 0.95),
            "p99": _percentile(values, 0.99),
            "max": values[-1],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    lines = (
        line
        for path in args.logs
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
    )
    print(json.dumps(summarize_lines(lines), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
