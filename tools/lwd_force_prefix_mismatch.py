# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Force a probe/reserve prefix mismatch to exercise the speculative correction.

The proxy sits between the edge and the cloud control endpoint and rewrites
the prefix hit in the probe reply to ``--hit-tokens``. The cloud's
``reserve()`` still computes the real hit H', so an edge that enqueues at the
probe hit P (``ready_wait=false``) deterministically runs into H' != P:

* ``--hit-tokens`` below the real hit: the edge starts embedding too late and
  the cloud refills ``[H', P)`` and gates the request until ``refill_done``.
* ``--hit-tokens`` above the real hit: the edge starts too early and the cloud
  truncates its reservation to the edge boundary.

Both wire formats are supported. Direct ``POST /v1/lwd/probe`` replies with
JSON (the edge reads the body, not the headers); gateway ``POST
/v1/chat/completions`` streams SSE whose first content deltas carry the
``edge_cloud_probe`` JSON, possibly split across events. Every other byte is
forwarded untouched.

Point the edge at the proxy (the cloud control URL for direct, ``gateway.url``
for gateway) and run, for example::

    python tools/lwd_force_prefix_mismatch.py \\
        --listen 127.0.0.1:8960 --upstream http://127.0.0.1:8000 \\
        --hit-tokens 896 --match-prompt-substring MISMATCH-MARKER-7f3a

``--hit-tokens`` must be a multiple of the reply's ``block_size`` so the edge's
``hit_tokens == hit_blocks * block_size`` check still passes.

The proxy can stay in the path permanently: every rewrite setting can be
changed at runtime without restarting it or the edge, so the edge
configuration is touched once::

    curl http://127.0.0.1:8960/control
    curl -X POST http://127.0.0.1:8960/control \\
        -d '{"enabled": false}'                      # plain forwarding
    curl -X POST http://127.0.0.1:8960/control \\
        -d '{"hit_tokens": 1792, "expect_hit": 0, "rewrites": 0}'
"""

from __future__ import annotations

import argparse
import codecs
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientTimeout, web

logger = logging.getLogger("lwd-force-mismatch")

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "content-encoding",
        "content-length",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "transfer-encoding",
        "upgrade",
    }
)
_PROBE_TYPE = "edge_cloud_probe"
_MAX_STARTUP_CHARS = 64 * 1024
_PROBE_PATH = "/v1/lwd/probe"


def _forward_headers(headers) -> dict[str, str]:
    return {
        name: value
        for name, value in headers.items()
        if name.lower() not in _HOP_BY_HOP and name.lower() != "host"
    }


def rewrite_hit(
    message: dict, hit_tokens: int, expect_hit: int | None = None
) -> tuple[int, int]:
    """Force ``hit_tokens`` on a probe reply; return the previous hit.

    Raises ``ValueError`` when the forced value is not block aligned or the
    real hit differs from ``expect_hit``; the caller forwards the reply
    untouched in both cases.
    """
    block_size = message["block_size"]
    if hit_tokens % block_size:
        raise ValueError(
            f"--hit-tokens {hit_tokens} is not a multiple of block_size {block_size}"
        )
    previous = (message["hit_tokens"], message["hit_blocks"])
    if expect_hit is not None and previous[0] != expect_hit:
        raise ValueError(
            f"real hit_tokens {previous[0]} differs from --expect-hit {expect_hit}"
        )
    message["hit_tokens"] = hit_tokens
    message["hit_blocks"] = hit_tokens // block_size
    return previous


def _delta_content(chunk: object) -> str | None:
    if not isinstance(chunk, dict):
        return None
    choices = chunk.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return None
    delta = choices[0].get("delta")
    content = delta.get("content") if isinstance(delta, dict) else None
    return content if isinstance(content, str) and content else None


def _sse_event(chunk: dict) -> str:
    return (
        "data: " + json.dumps(chunk, separators=(",", ":"), ensure_ascii=False) + "\n\n"
    )


class _SseSplitter:
    """Turn an SSE byte stream into complete events: ``(raw text, data payload)``.

    Events without a ``data:`` line yield ``None`` as the payload. The raw text
    is what gets forwarded when nothing is rewritten.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self._pending = ""
        self._lines: list[str] = []
        self._data: list[str] = []

    def feed(self, chunk: bytes) -> list[tuple[str, str | None]]:
        self._pending += self._decoder.decode(chunk)
        events = []
        while (end := self._pending.find("\n")) >= 0:
            line = self._pending[: end + 1]
            self._pending = self._pending[end + 1 :]
            if line in ("\n", "\r\n"):
                if self._lines:
                    # Keep the blank line: it terminates the event, and the
                    # forwarded text must stay byte-identical when untouched.
                    self._lines.append(line)
                    events.append(self._take())
                continue
            self._lines.append(line)
            if line.startswith("data:"):
                self._data.append(line[5:].lstrip(" "))
        return events

    def close(self) -> list[tuple[str, str | None]]:
        tail = self._decoder.decode(b"", True) + self._pending
        self._pending = ""
        if tail:
            self._lines.append(tail)
        return [self._take()] if self._lines else []

    def _take(self) -> tuple[str, str | None]:
        raw = "".join(self._lines)
        payload = "\n".join(self._data) if self._data else None
        self._lines, self._data = [], []
        return raw, payload


class _StartupRewriter:
    """Rewrite the startup frame of one gateway stream.

    The edge accumulates the ``delta.content`` pieces until they parse as the
    ``edge_cloud_probe`` JSON, so the frame may span several SSE events. Pieces
    are held until the JSON is complete; on a rewrite the held pieces are
    replaced by one event carrying the rewritten frame, otherwise they are
    forwarded verbatim and in order.
    """

    def __init__(self, state: _ProxyState, eligible: bool) -> None:
        self._state = state
        self._eligible = eligible
        self._held: list[str] = []
        self._accumulated = ""
        self.done = False

    def feed(self, raw: str, payload: str | None) -> list[str]:
        if self.done or payload is None or payload == "[DONE]":
            return [raw]
        try:
            outer = json.loads(payload)
        except json.JSONDecodeError:
            return [raw]
        content = _delta_content(outer)
        if content is None or (not self._accumulated and not content.startswith("{")):
            return [raw]
        self._held.append(raw)
        self._accumulated += content
        if len(self._accumulated) > _MAX_STARTUP_CHARS:
            return self._flush()
        try:
            inner = json.loads(self._accumulated)
        except json.JSONDecodeError:
            return []
        if not (isinstance(inner, dict) and inner.get("type") == _PROBE_TYPE):
            return self._flush()
        self.done = True
        held, self._held = self._held, []
        self._accumulated = ""
        return held if not self._eligible else self._rewrite(outer, inner, held)

    def _rewrite(self, outer: dict, inner: dict, held: list[str]) -> list[str]:
        try:
            previous = rewrite_hit(
                inner, self._state.hit_tokens, self._state.expect_hit
            )
        except ValueError as exc:
            logger.error(
                "gateway req=%s: %s; forwarding untouched", inner.get("request_id"), exc
            )
            return held
        logger.info(
            "gateway req=%s hit_tokens %d -> %d (hit_blocks %d -> %d)%s",
            inner.get("request_id"),
            previous[0],
            inner["hit_tokens"],
            previous[1],
            inner["hit_blocks"],
            " [dry-run]" if self._state.dry_run else "",
        )
        if self._state.dry_run:
            return held
        self._state.rewrites += 1
        outer["choices"][0]["delta"]["content"] = json.dumps(
            inner, separators=(",", ":"), ensure_ascii=False
        )
        return [_sse_event(outer)]

    def _flush(self) -> list[str]:
        held, self._held = self._held, []
        self._accumulated = ""
        return held


_CONTROL_TYPES = {
    "enabled": (bool,),
    "hit_tokens": (int, type(None)),
    "expect_hit": (int, type(None)),
    "match_prompt": (str, type(None)),
    "match_request_id": (str, type(None)),
    "max_rewrites": (int,),
    "dry_run": (bool,),
    "rewrites": (int,),
}


@dataclass
class _ProxyState:
    upstream: str
    hit_tokens: int | None
    max_rewrites: int
    match_request_id: str | None
    match_prompt: str | None
    dry_run: bool
    expect_hit: int | None
    enabled: bool
    session: ClientSession = field(init=False)
    rewrites: int = 0

    def upstream_url(self, path_qs: str) -> str:
        base = self.upstream.rstrip("/")
        if urlsplit(base).path:
            # A complete endpoint URL: forward every request there, keeping
            # only the incoming query instead of appending the path again.
            query = urlsplit(path_qs).query
            return f"{base}?{query}" if query else base
        return base + path_qs

    def settings(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in _CONTROL_TYPES}

    def update(self, changes: dict[str, object]) -> None:
        for name, value in changes.items():
            types = _CONTROL_TYPES.get(name)
            if types is None or not any(type(value) is t for t in types):
                raise ValueError(f"invalid control field {name}={value!r}")

        for name, value in changes.items():
            setattr(self, name, value)

    def body_matches(self, body: bytes) -> bool:
        return self.match_prompt is None or self.match_prompt.encode() in body

    def reply_matches(self, request_id: object, body_matches: bool) -> bool:
        if (
            not self.enabled
            or self.hit_tokens is None
            or not body_matches
            or (self.max_rewrites and self.rewrites >= self.max_rewrites)
        ):
            return False
        return self.match_request_id is None or request_id == self.match_request_id


async def _direct_reply(
    request: web.Request, upstream, state: _ProxyState, body_matches: bool
) -> web.Response:
    raw = await upstream.read()
    headers = _forward_headers(upstream.headers)
    try:
        message = json.loads(raw)
    except json.JSONDecodeError:
        message = None
    if isinstance(message, dict) and message.get("type") == _PROBE_TYPE:
        if state.reply_matches(message.get("request_id"), body_matches):
            try:
                previous = rewrite_hit(message, state.hit_tokens, state.expect_hit)
            except ValueError as exc:
                logger.error(
                    "direct req=%s: %s; forwarding untouched",
                    message.get("request_id"),
                    exc,
                )
                previous = None
            if previous is not None:
                logger.info(
                    "direct req=%s hit_tokens %d -> %d (hit_blocks %d -> %d)%s",
                    message.get("request_id"),
                    previous[0],
                    message["hit_tokens"],
                    previous[1],
                    message["hit_blocks"],
                    " [dry-run]" if state.dry_run else "",
                )
                if not state.dry_run:
                    state.rewrites += 1
                    raw = json.dumps(message, separators=(",", ":")).encode()
        elif state.match_request_id is not None:
            logger.debug("direct req=%s skipped", message.get("request_id"))
    return web.Response(status=upstream.status, body=raw, headers=headers)


async def _stream_reply(
    request: web.Request, upstream, state: _ProxyState, body_matches: bool
) -> web.StreamResponse:
    response = web.StreamResponse(
        status=upstream.status, headers=_forward_headers(upstream.headers)
    )
    await response.prepare(request)
    content_type = upstream.headers.get("Content-Type", "")
    if "text/event-stream" not in content_type:
        async for chunk in upstream.content.iter_any():
            await response.write(chunk)
        await response.write_eof()
        return response
    rewriter = _StartupRewriter(state, state.reply_matches(None, body_matches))
    splitter = _SseSplitter()
    async for chunk in upstream.content.iter_any():
        for text in _rewrite_events(splitter.feed(chunk), rewriter):
            await response.write(text.encode())
    for text in _rewrite_events(splitter.close(), rewriter):
        await response.write(text.encode())
    await response.write_eof()
    return response


def _rewrite_events(
    events: list[tuple[str, str | None]], rewriter: _StartupRewriter
) -> list[str]:
    texts = []
    for raw, payload in events:
        texts.extend(rewriter.feed(raw, payload))
    return texts


async def _proxy(request: web.Request) -> web.StreamResponse:
    state: _ProxyState = request.app["state"]
    body = await request.read()
    body_matches = state.body_matches(body)
    headers = _forward_headers(request.headers) | {"Accept-Encoding": "identity"}
    forwarded_to = state.upstream_url(request.path_qs)
    try:
        async with state.session.request(
            request.method,
            forwarded_to,
            headers=headers,
            data=body,
        ) as upstream:
            logger.info(
                "%s %s -> %s %s",
                request.method,
                request.path_qs,
                upstream.status,
                forwarded_to,
            )
            if request.path.endswith(_PROBE_PATH) and upstream.status == 200:
                return await _direct_reply(request, upstream, state, body_matches)
            return await _stream_reply(request, upstream, state, body_matches)
    except ConnectionResetError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "%s %s -> %s: %s", request.method, request.path_qs, forwarded_to, exc
        )
        raise


async def _health(request: web.Request) -> web.Response:
    state: _ProxyState = request.app["state"]
    return web.json_response({"status": "ok", "rewrites": state.rewrites})


async def _control(request: web.Request) -> web.Response:
    """Read (GET) or change (POST JSON) the rewrite settings at runtime."""
    state: _ProxyState = request.app["state"]
    if request.method == "GET":
        return web.json_response(state.settings())
    try:
        changes = await request.json()
        if not isinstance(changes, dict):
            raise ValueError("control body must be a JSON object")
        state.update(changes)
    except (ValueError, json.JSONDecodeError) as exc:
        return web.json_response({"error": str(exc)}, status=400)
    logger.info("control updated: %s", state.settings())
    return web.json_response(state.settings())


async def _session_ctx(app: web.Application) -> AsyncIterator[None]:
    state: _ProxyState = app["state"]
    state.session = ClientSession(timeout=ClientTimeout(total=None, sock_connect=10.0))
    yield
    await state.session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--listen", default="127.0.0.1:8960", help="host:port to serve on"
    )
    parser.add_argument(
        "--upstream",
        required=True,
        help="scheme://host:port of the real gateway or cloud control server "
        "(request paths are forwarded as-is), or its complete endpoint URL",
    )
    parser.add_argument(
        "--hit-tokens", type=int, help="probe hit to force (settable via /control)"
    )
    parser.add_argument(
        "--match-request-id", help="only rewrite the reply of this request id"
    )
    parser.add_argument(
        "--match-prompt-substring",
        help="only rewrite requests whose body contains this text (gateway)",
    )
    parser.add_argument(
        "--max-rewrites",
        type=int,
        default=1,
        help="rewrite the first N matching replies, 0 for every match (default 1)",
    )
    parser.add_argument(
        "--expect-hit",
        type=int,
        help="only rewrite when the real hit equals this value (guards the test setup)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="log the rewrite without applying it"
    )
    args = parser.parse_args()
    host, _, port = args.listen.rpartition(":")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    state = _ProxyState(
        upstream=args.upstream,
        hit_tokens=args.hit_tokens,
        max_rewrites=args.max_rewrites,
        match_request_id=args.match_request_id,
        match_prompt=args.match_prompt_substring,
        dry_run=args.dry_run,
        expect_hit=args.expect_hit,
        enabled=True,
    )
    app = web.Application()
    app["state"] = state
    app.cleanup_ctx.append(_session_ctx)
    app.router.add_get("/health", _health)
    app.router.add_get("/control", _control)
    app.router.add_post("/control", _control)
    app.router.add_route("*", "/{tail:.*}", _proxy)
    logger.info(
        "listening on %s -> %s, hit_tokens=%s expect_hit=%s max_rewrites=%d dry_run=%s",
        args.listen,
        args.upstream,
        args.hit_tokens,
        args.expect_hit,
        args.max_rewrites,
        args.dry_run,
    )
    web.run_app(
        app, host=host or "0.0.0.0", port=int(port), print=None, access_log=None
    )


if __name__ == "__main__":
    main()
