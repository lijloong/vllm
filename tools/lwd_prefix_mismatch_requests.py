# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Send the requests that exercise the probe/reserve prefix mismatch cases.

Companion to ``lwd_force_prefix_mismatch.py``. Every case has its own
deterministic shared prefix (about 2048 tokens, so a warm edge probe reports
a hit of 1792 at block_size 896) followed by a unique suffix that carries a
marker the model is asked to echo back, so the reference and test outputs
have exactly one correct form to compare:

    A  truncation   prefix A cached (real hit 1792), proxy forces 896
    B  refill full  prefix B never seen (real hit 0), proxy forces 1792
    C  refill part  only the first 896 tokens of prefix C cached, proxy forces 1792

Roles:

    warm      case A: cache prefix A (no marker)
    head      case C: cache only block 0 of prefix C (no marker)
    reference send the case prompt unchanged (run the proxy with --dry-run)
    test      send the same prompt while the proxy rewrites it

``reference`` and ``test`` send the identical prompt with greedy decoding, so
their outputs are comparable. Pass ``--tokenizer <model>`` to size the shared
prefix in exact tokens with the served model's tokenizer; otherwise the word
count is a lower bound and the proxy's ``--expect-hit`` check guards the setup.

Example::

    python tools/lwd_prefix_mismatch_requests.py \\
        --edge-url http://127.0.0.1:8000 --model <served model> \\
        --tokenizer /path/to/model --case A --role reference
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout

_SHARED_WORDS = 1950
_SHARED_TOKENS = 2048
_HEAD_WORDS = 1100
_HEAD_MIN_TOKENS = 912
_CASE_SEEDS = {"A": 11, "B": 22, "C": 33}
_VOCAB = [
    "time",
    "year",
    "people",
    "way",
    "day",
    "man",
    "thing",
    "woman",
    "life",
    "child",
    "world",
    "school",
    "state",
    "family",
    "student",
    "group",
    "country",
    "problem",
    "hand",
    "part",
    "place",
    "case",
    "week",
    "company",
    "system",
    "program",
    "question",
    "work",
    "government",
    "number",
    "night",
    "point",
    "home",
    "water",
    "room",
    "mother",
    "area",
    "money",
    "story",
    "fact",
    "month",
    "lot",
    "right",
    "study",
    "book",
    "eye",
    "job",
    "word",
    "business",
    "issue",
    "side",
    "kind",
    "head",
    "house",
    "service",
    "friend",
    "father",
    "power",
    "hour",
    "game",
    "line",
    "end",
    "member",
    "law",
    "car",
    "city",
    "community",
    "name",
    "president",
    "team",
    "minute",
    "idea",
    "kid",
    "body",
    "information",
    "back",
    "parent",
    "face",
    "others",
    "level",
    "office",
    "door",
    "health",
    "person",
    "art",
    "war",
    "history",
    "party",
    "result",
    "change",
    "morning",
    "reason",
    "research",
    "girl",
    "guy",
    "moment",
    "air",
    "teacher",
    "force",
    "education",
    "foot",
    "boy",
    "age",
    "policy",
    "process",
    "music",
    "market",
    "sense",
    "nation",
    "plan",
    "college",
    "interest",
    "death",
    "experience",
    "effect",
    "use",
    "class",
    "control",
    "care",
    "field",
    "development",
    "role",
    "effort",
    "rate",
    "heart",
    "drug",
    "show",
    "leader",
    "light",
    "voice",
    "wife",
    "whole",
    "police",
    "mind",
    "price",
    "report",
    "decision",
    "son",
    "view",
    "relationship",
    "town",
    "road",
    "arm",
    "difference",
    "value",
    "building",
    "action",
    "model",
    "season",
    "society",
    "tax",
    "director",
    "position",
    "player",
    "record",
    "paper",
    "space",
    "ground",
    "form",
    "event",
    "official",
    "matter",
    "center",
    "couple",
    "site",
    "project",
    "activity",
    "star",
    "table",
    "need",
    "court",
    "oil",
    "situation",
    "cost",
    "industry",
    "figure",
    "street",
    "image",
    "phone",
    "data",
    "picture",
    "practice",
    "piece",
    "land",
    "product",
    "doctor",
    "wall",
    "patient",
    "worker",
    "news",
    "test",
    "movie",
    "north",
    "love",
    "support",
    "technology",
    "step",
    "baby",
    "computer",
    "type",
    "attention",
    "film",
    "tree",
    "source",
    "truth",
    "performance",
    "radio",
    "board",
    "distribution",
    "mode",
    "driver",
    "shape",
    "client",
]


def _words(rng: random.Random, count: int) -> list[str]:
    words: list[str] = []
    while len(words) < count:
        words.extend(rng.choice(_VOCAB) for _ in range(rng.randint(12, 24)))
        words[-1] += "."
    return words[:count]


def _shared_prefix(case: str, salt: int = 0) -> list[str]:
    return _words(random.Random(_CASE_SEEDS[case] + 1000 * salt), _SHARED_WORDS)


def _trim_to_tokens(text: str, encode, target: int) -> tuple[str, int]:
    words = text.split(" ")
    count = len(encode(text))
    while count > target:
        words = words[: len(words) * target // count]
        count = len(encode(" ".join(words)))
    return " ".join(words), count


def _tokenizer_encode(name: str):
    import contextlib
    import io
    import warnings

    warnings.simplefilter("ignore", FutureWarning)
    with contextlib.redirect_stderr(io.StringIO()):  # triton deprecation noise
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name)

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text)

    return encode


def build_prompt(
    case: str, role: str, encode=None, salt: int = 0
) -> tuple[str, dict[str, int]]:
    """Return the prompt and the token counts that matter for the case."""
    words = _shared_prefix(case, salt)
    stats: dict[str, int] = {}
    if role == "head":
        head = words[:_HEAD_WORDS]
        if encode is not None:
            while len(encode(" ".join(head))) < _HEAD_MIN_TOKENS:
                head.append(words[len(head)])
        prompt = " ".join(head) + " Summarize the records above in one short sentence."
        stats["shared_tokens"] = len(encode(prompt)) if encode else len(head)
        return prompt, stats
    prefix = " ".join(words)
    if encode is not None:
        prefix, stats["shared_tokens"] = _trim_to_tokens(prefix, encode, _SHARED_TOKENS)
    else:
        stats["shared_tokens"] = len(words)
    marker = f"MISMATCH-MARKER-{case}"
    # An answer with exactly one correct form: a near-tie question would let
    # the numeric difference between cached and recomputed prefill flip the
    # text and make the reference/test diff meaningless.
    prompt = (
        f"{prefix} {marker} Reply with exactly the marker string that appears "
        "in the text above, in capital letters and nothing else."
    )
    stats["prompt_tokens"] = len(encode(prompt)) if encode else -1
    return prompt, stats


async def _stream(
    session: ClientSession, url: str, payload: dict, out_path: Path
) -> tuple[str, float, str, str]:
    """Send one streaming chat request.

    Returns (request id, ttft_ms, content text, reasoning text). Thinking
    models may spend the whole budget in ``reasoning_content``, so both are
    collected; a stream that carries neither is an error, not an empty answer.
    """
    started = time.monotonic()
    request_id, first_token_at = "", 0.0
    content: list[str] = []
    reasoning: list[str] = []
    raw_events: list[str] = []
    finish_reason = None
    async with session.post(url, json=payload) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {await response.text()}")
        async for raw in response.content:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            raw_events.append(data)
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(f"stream error: {chunk['error']}")
            request_id = request_id or chunk.get("id", "")
            choice = (chunk.get("choices") or [{}])[0]
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = choice.get("delta") or {}
            for target, key in ((content, "content"), (reasoning, "reasoning_content")):
                piece = delta.get(key)
                if isinstance(piece, str) and piece:
                    if not content and not reasoning:
                        first_token_at = time.monotonic()
                    target.append(piece)
    out_path.with_suffix(".sse").write_text("\n".join(raw_events), encoding="utf-8")
    if not content and not reasoning:
        raise RuntimeError(
            f"stream ended without any content or reasoning delta "
            f"(finish_reason={finish_reason!r}, events={len(raw_events)}); "
            f"raw stream saved to {out_path.with_suffix('.sse')}: "
            f"{' | '.join(raw_events)[:600]}"
        )
    text = "".join(content)
    out_path.write_text(text or "".join(reasoning), encoding="utf-8")
    return request_id, (first_token_at - started) * 1000.0, text, "".join(reasoning)


async def _run(args: argparse.Namespace) -> None:
    encode = _tokenizer_encode(args.tokenizer) if args.tokenizer else None
    prompt, stats = build_prompt(args.case, args.role, encode, args.salt)
    if args.print_prompt:
        print(prompt)
        return
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "stream": True,
    }
    if args.no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    out_path = Path(args.out_dir) / f"{args.role}_{args.case}.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        async with ClientSession(timeout=ClientTimeout(total=1800)) as session:
            request_id, ttft_ms, text, reasoning = await _stream(
                session,
                args.edge_url.rstrip("/") + "/v1/chat/completions",
                payload,
                out_path,
            )
    except RuntimeError as exc:
        sys.exit(f"error: case={args.case} role={args.role}: {exc}")
    print(
        f"case={args.case} role={args.role} id={request_id} ttft_ms={ttft_ms:.1f} "
        f"content_chars={len(text)} reasoning_chars={len(reasoning)} "
        f"{stats} out={out_path}"
    )
    print(f"text: {text}")
    if reasoning:
        print(f"reasoning: {reasoning[:200]}{'...' if len(reasoning) > 200 else ''}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge-url", required=True, help="edge OpenAI server base URL")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--case", choices=sorted(_CASE_SEEDS), required=True)
    parser.add_argument(
        "--role", choices=["warm", "head", "reference", "test"], required=True
    )
    parser.add_argument("--tokenizer", help="model path or name used to count tokens")
    parser.add_argument(
        "--salt",
        type=int,
        default=0,
        help="pick another shared prefix per case (fresh salt = cold cache)",
    )
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument(
        "--no-think",
        action="store_true",
        help="disable thinking (chat_template_kwargs.enable_thinking=false) so the "
        "answer lands in content instead of reasoning_content",
    )
    parser.add_argument(
        "--out-dir", default=".", help="where response texts are written"
    )
    parser.add_argument(
        "--print-prompt", action="store_true", help="only print the prompt"
    )
    args = parser.parse_args()
    if args.role == "head" and args.case != "C":
        parser.error("--role head only applies to --case C")
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
