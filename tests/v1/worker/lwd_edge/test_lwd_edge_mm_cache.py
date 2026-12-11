# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Edge multimodal encoder cache: video budgeting and byte eviction.

A video spans thousands of vision tokens, so the edge encodes video items one
at a time instead of packing a multi-video batch into one forward, and evicts
by bytes instead of entry count.
"""

from __future__ import annotations

import pytest
import torch

from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.core.sched.output import LwdEmbedBatch
from vllm.v1.worker.lwd_edge import lwd_edge_mm_cache
from vllm.v1.worker.lwd_edge.lwd_edge_mm_cache import LwdEdgeMmCache

DEVICE = torch.device("cpu")


class _RecordingEncoder(torch.nn.Module):
    """Encoder stand-in that records how many items each forward received."""

    def __init__(self, tokens_per_item: int) -> None:
        super().__init__()
        self.tokens_per_item = tokens_per_item
        self.calls: list[int] = []

    def embed_multimodal(self, **kwargs: object) -> list[torch.Tensor]:
        batch = next(iter(kwargs.values()))
        assert isinstance(batch, torch.Tensor)
        num_items = batch.shape[0]
        self.calls.append(num_items)
        return [
            torch.zeros(self.tokens_per_item, dtype=torch.float32)
            for _ in range(num_items)
        ]


def _feature(
    modality: str,
    identifier: str,
    offset: int,
    length: int,
    grid_thw: tuple[int, int, int] | None = None,
) -> MultiModalFeatureSpec:
    field_name = "pixel_values_videos" if modality == "video" else "pixel_values"
    fields = {
        field_name: MultiModalFieldElem(
            data=torch.zeros(1, 4),
            field=MultiModalFieldConfig.batched(modality).field,
        )
    }
    if grid_thw is not None:
        fields["video_grid_thw"] = MultiModalFieldElem(
            data=torch.tensor(grid_thw),
            field=MultiModalFieldConfig.batched(modality).field,
        )
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(fields),
        modality=modality,
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def _batch() -> LwdEmbedBatch:
    return LwdEmbedBatch(
        req_ids=["r"],
        token_ids=[list(range(16))],
        prompt_offsets=[0],
    )


def test_video_items_are_encoded_one_at_a_time() -> None:
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register(
        "r",
        [
            _feature("image", "img-0", 0, 4),
            _feature("image", "img-1", 4, 4),
            _feature("video", "vid-0", 8, 4),
            _feature("video", "vid-1", 12, 4),
        ],
    )
    encoder = _RecordingEncoder(tokens_per_item=4)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert encoder.calls == [2, 1, 1]
    assert sorted(cache._hash_embeds) == ["img-0", "img-1", "vid-0", "vid-1"]


def test_eviction_follows_the_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two 32-byte outputs against a 40-byte budget: the older entry goes.
    monkeypatch.setattr(lwd_edge_mm_cache, "_LWD_MM_HASH_CACHE_MAX_BYTES", 40)
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("r", [_feature("image", "a", 0, 4), _feature("image", "b", 4, 4)])
    encoder = _RecordingEncoder(tokens_per_item=8)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert sorted(cache._hash_embeds) == ["b"]
    with pytest.raises(RuntimeError, match="mm embeds missing"):
        cache.encoder_outputs("r", 0, 16)


def test_item_larger_than_the_budget_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lwd_edge_mm_cache, "_LWD_MM_HASH_CACHE_MAX_BYTES", 8)
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("r", [_feature("video", "vid-0", 0, 4)])
    encoder = _RecordingEncoder(tokens_per_item=64)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert sorted(cache._hash_embeds) == ["vid-0"]


def test_second_encode_is_a_cache_hit() -> None:
    """A repeated feature must not re-run the encoder."""
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("r", [_feature("video", "vid-0", 0, 4)])
    encoder = _RecordingEncoder(tokens_per_item=4)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)
    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert encoder.calls == [1]


def test_length_mismatch_guard_logs_and_returns_no_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard must stay loud: it silently embeds placeholders as text."""
    errors: list[str] = []

    class _RecordingLogger:
        def debug(self, fmt: str, *args: object) -> None:
            pass

        def error(self, fmt: str, *args: object) -> None:
            errors.append(fmt % args if args else fmt)

    monkeypatch.setattr(lwd_edge_mm_cache, "lwd_logger", _RecordingLogger())
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("r", [_feature("video", "vid-0", 0, 4)])
    encoder = _RecordingEncoder(tokens_per_item=4)
    batch = LwdEmbedBatch(req_ids=["r"], token_ids=[list(range(16))], prompt_offsets=[])

    mm_embeds, is_mm = cache.gather_chunk(batch, encoder, DEVICE, pin_memory=False)

    assert mm_embeds == []
    assert not is_mm.any()
    assert encoder.calls == []
    assert len(errors) == 1
    assert "embedded as text" in errors[0]


def test_images_are_split_by_the_encoder_token_budget() -> None:
    """One encoder forward must stay within the per-forward token budget."""
    cache = LwdEdgeMmCache(encoder_token_budget=8)
    cache.register("r", [_feature("image", f"img-{i}", i * 4, 4) for i in range(4)])
    encoder = _RecordingEncoder(tokens_per_item=4)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert encoder.calls == [2, 2]
    assert sorted(cache._hash_embeds) == ["img-0", "img-1", "img-2", "img-3"]


def test_oversized_item_is_encoded_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An item above the budget cannot be split, so it gets its own forward."""
    warnings: list[str] = []

    class _RecordingLogger:
        def debug(self, fmt: str, *args: object) -> None:
            pass

        def warning(self, fmt: str, *args: object) -> None:
            warnings.append(fmt % args if args else fmt)

        def error(self, fmt: str, *args: object) -> None:
            pass

    monkeypatch.setattr(lwd_edge_mm_cache, "lwd_logger", _RecordingLogger())
    cache = LwdEdgeMmCache(encoder_token_budget=4)
    cache.register(
        "r",
        [_feature("image", "big", 0, 16), _feature("image", "small", 16, 4)],
    )
    encoder = _RecordingEncoder(tokens_per_item=4)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert encoder.calls == [1, 1]
    assert any("above the per-forward budget" in line for line in warnings)


def test_pruned_prompt_rows_do_not_shrink_the_encoder_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EVS prunes prompt rows, never the vision-tower input grid."""
    warnings: list[str] = []

    class _RecordingLogger:
        def debug(self, fmt: str, *args: object) -> None:
            pass

        def warning(self, fmt: str, *args: object) -> None:
            warnings.append(fmt % args if args else fmt)

        def error(self, fmt: str, *args: object) -> None:
            pass

    monkeypatch.setattr(lwd_edge_mm_cache, "lwd_logger", _RecordingLogger())
    cache = LwdEdgeMmCache(encoder_token_budget=8, video_spatial_merge_size=2)
    cache.register("r", [_feature("video", "vid", 0, 2, grid_thw=(4, 4, 4))])
    encoder = _RecordingEncoder(tokens_per_item=2)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert encoder.calls == [1]
    assert any("needs 16 vision tokens" in line for line in warnings)


def test_gather_keeps_request_boundaries() -> None:
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("r1", [_feature("image", "img-1", 0, 2)])
    cache.register("r2", [_feature("video", "vid-2", 0, 2)])
    encoder = _RecordingEncoder(tokens_per_item=2)
    batch = LwdEmbedBatch(
        req_ids=["r1", "r2"],
        token_ids=[[0, 1], [2, 3]],
        prompt_offsets=[0, 0],
    )

    grouped, is_mm = cache.gather_chunk_by_request(
        batch, encoder, DEVICE, pin_memory=False
    )

    assert [len(req_rows) for req_rows in grouped] == [1, 1]
    assert [tuple(req_rows[0].shape) for req_rows in grouped] == [(2,), (2,)]
    assert is_mm.tolist() == [True, True]
