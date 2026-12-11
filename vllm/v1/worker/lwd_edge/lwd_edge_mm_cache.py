# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Edge-side multimodal cache (moved verbatim from LwdEdgeWorker).

Two registries with different lifecycles: per-request feature
bookkeeping (position info; released when the request's chunks pass all
MM windows or the request finishes) and content-hash shared encoder
outputs (FIFO eviction, NOT request-scoped — the first reference-count
design evicted shared entries before later requests arrived and the
same image was re-encoded 30-way under concurrency).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from itertools import groupby
from typing import TYPE_CHECKING

import torch

from vllm.lwd_logger import lwd_logger

if TYPE_CHECKING:
    from vllm.multimodal.inputs import (
        BatchedTensorInputs,
        MultiModalFeatureSpec,
        MultiModalKwargsItem,
        PlaceholderRange,
    )
    from vllm.v1.core.sched.output import LwdEmbedBatch

# mm_hash encode cache capacity (bytes of encoder output; one 1080p image is
# about 26MB HBM, one video is an order of magnitude more).
_LWD_MM_HASH_CACHE_MAX_BYTES = 1 << 30


class LwdEdgeMmCache:
    """Per-request MM feature bookkeeping + hash-shared encoder outputs."""

    def __init__(
        self,
        encoder_token_budget: int,
        video_spatial_merge_size: int | None = None,
    ) -> None:
        self._encoder_token_budget = encoder_token_budget
        self._video_spatial_merge_size = video_spatial_merge_size
        self._features: dict[str, list[MultiModalFeatureSpec]] = {}
        self._hash_embeds: dict[str, object] = {}
        self._hash_embed_sizes: dict[str, int] = {}
        self._hash_embeds_nbytes = 0

    def register(self, req_id: str, feats: list[MultiModalFeatureSpec]) -> None:
        """Record a new request's MM features (first chunk carries data)."""
        self._features[req_id] = feats

    def snapshot_features(
        self, req_ids: list[str]
    ) -> dict[str, list[MultiModalFeatureSpec] | None]:
        return {req_id: self._features.get(req_id) for req_id in req_ids}

    def restore_features(
        self, snapshot: dict[str, list[MultiModalFeatureSpec] | None]
    ) -> None:
        for req_id, features in snapshot.items():
            if features is None:
                self._features.pop(req_id, None)
            else:
                self._features[req_id] = features

    def release_finished(self, finished_req_ids: list[str]) -> None:
        """Completion backstop: when a request finishes (abort included),
        drop its mm feature/position registration (the healthy path already
        removed it early once the chunk window passed all mm segments)."""
        for req_id in finished_req_ids:
            self.release_request(req_id)

    def _features_in_window(
        self, req_id: str, p_offset: int, n: int
    ) -> list[MultiModalFeatureSpec]:
        chunk_end = p_offset + n
        return [
            feature
            for feature in self._features.get(req_id) or []
            if p_offset < feature.mm_position.offset + feature.mm_position.length
            and feature.mm_position.offset < chunk_end
        ]

    def encode_missing(
        self,
        batch_meta: LwdEmbedBatch,
        model: torch.nn.Module,
        device: torch.device,
        pin_memory: bool,
    ) -> None:
        """Encode cache misses only for features intersecting this chunk.

        Cross-request batching mirrors the centralized _execute_mm_encoder
        (one forward for the whole batch instead of N per-request calls):
        under eager ViT the fixed per-call overhead (per-op dispatch, H2D,
        syncs) dominates, and serializing per request would pay it N times
        — those serial calls also sit inside the worker's embed execution
        and block later unembed deliveries. Cache key (identifier) and
        backfill order = collection order (req_ids order × per-request
        feature order), and the outputs are consumed in the same order — any
        misordering misattributes embeddings, with a total-count assert as
        the backstop."""
        missing_features = []
        missing_data = []
        for req_id, token_ids, p_offset in zip(
            batch_meta.req_ids, batch_meta.token_ids, batch_meta.prompt_offsets
        ):
            for f in self._features_in_window(req_id, p_offset, len(token_ids)):
                if f.identifier not in self._hash_embeds:
                    if f.data is None:
                        # Without data the image embeds cannot be computed —
                        # silently skipping would embed image tokens as text;
                        # fail fast.
                        missing_data.append((req_id, f.identifier))
                    else:
                        missing_features.append(f)
        if missing_data:
            raise RuntimeError(
                f"[LWD] mm feature data missing: {missing_data}; "
                "cannot compute image embeddings; "
                "check mm processor/receiver cache chain"
            )
        if not missing_features:
            lwd_logger.debug(
                "[Lwd][perf] mm-encoder reqs=%d items=0 (all cached)",
                len(batch_meta.req_ids),
            )
            return
        _t_enc = time.monotonic()

        outputs: list[object] = []
        for modality, group in groupby(missing_features, key=lambda f: f.modality):
            for chunk in _split_by_token_budget(
                list(group),
                self._encoder_token_budget,
                self._video_spatial_merge_size,
            ):
                items = [
                    (modality, feature.data)
                    for feature in chunk
                    if feature.data is not None
                ]
                for (
                    batch_modality,
                    num_items,
                    mm_kwargs_batch,
                ) in _iter_encode_batches(
                    modality,
                    items,
                    device=device,
                    pin_memory=pin_memory,
                ):
                    batch_outputs = model.embed_multimodal(**mm_kwargs_batch)
                    assert len(batch_outputs) == num_items, (
                        f"encoder outputs {len(batch_outputs)} != items "
                        f"{num_items} (modality={batch_modality})"
                    )
                    outputs.extend(batch_outputs)
        assert len(outputs) == len(missing_features), (
            f"encoder outputs {len(outputs)} != "
            f"missing features {len(missing_features)}"
        )
        for feature, output in zip(missing_features, outputs, strict=True):
            self._store_embed(feature.identifier, output)
        # Encoder runs only on cache misses; cache hits are not re-encoded.
        lwd_logger.debug(
            "[Lwd][perf] mm-encoder reqs=%d items=%d dur=%.2fms",
            len(batch_meta.req_ids),
            len(missing_features),
            (time.monotonic() - _t_enc) * 1000,
        )

    def _store_embed(self, identifier: str, embeds: object) -> None:
        """Cache one encoder output and evict FIFO until the budget fits.

        The entry just stored always survives, so an item larger than the
        whole budget is still usable for the request that produced it.
        """
        size = _embeds_nbytes(embeds)
        self._hash_embeds[identifier] = embeds
        self._hash_embed_sizes[identifier] = size
        self._hash_embeds_nbytes += size
        while (
            self._hash_embeds_nbytes > _LWD_MM_HASH_CACHE_MAX_BYTES
            and len(self._hash_embeds) > 1
        ):
            evicted = next(iter(self._hash_embeds))
            self._hash_embeds.pop(evicted)
            self._hash_embeds_nbytes -= self._hash_embed_sizes.pop(evicted)

    def encoder_outputs(
        self, req_id: str, p_offset: int, n: int
    ) -> list[tuple[PlaceholderRange, torch.Tensor]]:
        """Read cached encoder outputs for features intersecting this chunk.

        Encoding moved up to the batch level (encode_missing, one grouped
        batch); this reads the cache only — a miss here means the batch
        encode skipped it, so fail fast. Encoded outputs are shared across
        requests by content hash (mm_hash/identifier) — the same
        granularity as the centralized encoder cache, so same-image reuse
        never re-encodes; position info (mm_position) stays per-request,
        only the encoded outputs are shared; capacity eviction is FIFO and
        does not follow request lifetime. release_request drops the
        request's positional features when the chunk window passes all mm
        segments or on the finished_req_ids backstop (the encode cache is
        untouched)."""
        features = self._features_in_window(req_id, p_offset, n)
        if not features:
            return []
        missing = [
            f.identifier for f in features if f.identifier not in self._hash_embeds
        ]
        if missing:
            raise RuntimeError(
                f"[LWD] mm embeds missing from batch encode: req={req_id} "
                f"(mm_hashes={missing})"
            )
        return [(f.mm_position, self._hash_embeds[f.identifier]) for f in features]

    def release_request(self, req_id: str) -> None:
        """Release the request's mm positional features; hash-encoded outputs
        are not released with the request (capacity eviction, see
        encoder_outputs)."""
        self._features.pop(req_id, None)

    def gather_chunk_by_request(
        self,
        batch_meta: LwdEmbedBatch,
        model: torch.nn.Module,
        device: torch.device,
        pin_memory: bool,
    ) -> tuple[list[list[torch.Tensor]], torch.Tensor]:
        """Collect this chunk's mm rows grouped by request.

        Pruning models append position channels that must be stripped per
        request before merging, so the caller needs the request boundary that
        the flat ``gather_chunk`` contract deliberately hides.
        """
        total = sum(len(t) for t in batch_meta.token_ids)
        is_mm = torch.zeros(total, dtype=torch.bool)
        mm_embeds: list[list[torch.Tensor]] = []
        lwd_logger.debug(
            "[Lwd][perf] mm-gather reqs=%d offsets=%d registered_reqs=%d",
            len(batch_meta.req_ids),
            len(batch_meta.prompt_offsets),
            len(self._features),
        )
        if len(batch_meta.prompt_offsets) != len(batch_meta.req_ids):
            lwd_logger.error(
                "[LWD] embed batch prompt_offsets=%d != req_ids=%d (reqs=%s); "
                "multimodal placeholders would be embedded as text",
                len(batch_meta.prompt_offsets),
                len(batch_meta.req_ids),
                batch_meta.req_ids,
            )
            return mm_embeds, is_mm
        self.encode_missing(batch_meta, model, device, pin_memory)
        req_start = 0
        for req_id, token_ids, p_offset in zip(
            batch_meta.req_ids, batch_meta.token_ids, batch_meta.prompt_offsets
        ):
            n = len(token_ids)
            features = self._features.get(req_id) or []
            max_end = max(
                (f.mm_position.offset + f.mm_position.length for f in features),
                default=0,
            )
            req_embeds: list[torch.Tensor] = []
            cached = self.encoder_outputs(req_id, p_offset, n)
            for pos_info, item_embeds in cached:
                start_pos = pos_info.offset
                num_encoder_tokens = pos_info.length
                start_idx = max(p_offset - start_pos, 0)
                end_idx = min(p_offset - start_pos + n, num_encoder_tokens)
                if start_idx >= end_idx:
                    continue
                req_start_pos = req_start + start_pos - p_offset
                if (is_embed := pos_info.is_embed) is not None:
                    s, e = pos_info.get_embeds_indices_in_range(start_idx, end_idx)
                    if s == e:
                        continue
                    rows = item_embeds[s:e]
                    is_mm[req_start_pos + start_idx : req_start_pos + end_idx] |= (
                        is_embed[start_idx:end_idx]
                    )
                else:
                    rows = item_embeds[start_idx:end_idx]
                    is_mm[req_start_pos + start_idx : req_start_pos + end_idx] = True
                req_embeds.append(rows)
            mm_embeds.append(req_embeds)
            if features and p_offset + n >= max_end:
                self.release_request(req_id)
            req_start += n
        return mm_embeds, is_mm

    def gather_chunk(
        self,
        batch_meta: LwdEmbedBatch,
        model: torch.nn.Module,
        device: torch.device,
        pin_memory: bool,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Collect mm embeds rows for this chunk window + build the mask."""
        mm_embeds, is_mm = self.gather_chunk_by_request(
            batch_meta, model, device, pin_memory
        )
        return [rows for req_rows in mm_embeds for rows in req_rows], is_mm


def _split_by_token_budget(
    features: list[MultiModalFeatureSpec],
    budget: int,
    video_spatial_merge_size: int | None = None,
) -> Iterator[list[MultiModalFeatureSpec]]:
    """Group features so one encoder forward stays within ``budget``.

    A single item larger than the budget still goes alone: the encoder
    cannot split one video, and native vLLM sizes its budget the same way
    (``max(max_num_encoder_input_tokens, max_tokens_per_mm_item)``).
    Pruning changes the prompt rows but not the vision-tower input, so video
    uses its original grid token count whenever the model exposes one.
    """
    batch: list[MultiModalFeatureSpec] = []
    tokens = 0
    for feature in features:
        item_tokens = _encoder_input_tokens(feature, video_spatial_merge_size)
        if item_tokens > budget:
            lwd_logger.warning(
                "[LWD] mm item %s needs %d vision tokens, above the "
                "per-forward budget %d; encoding it alone",
                feature.identifier,
                item_tokens,
                budget,
            )
        if batch and tokens + item_tokens > budget:
            yield batch
            batch, tokens = [], 0
        batch.append(feature)
        tokens += item_tokens
    if batch:
        yield batch


def _encoder_input_tokens(
    feature: MultiModalFeatureSpec, video_spatial_merge_size: int | None
) -> int:
    """Vision-tower rows, independent of prompt-side video pruning."""
    if feature.modality == "video" and video_spatial_merge_size is not None:
        data = feature.data
        if data is not None and "video_grid_thw" in data:
            grid = data["video_grid_thw"].data
            if isinstance(grid, torch.Tensor) and grid.numel() == 3:
                t, h, w = (int(value) for value in grid.reshape(-1).tolist())
                return t * h * w // video_spatial_merge_size**2
    return feature.mm_position.get_num_embeds()


def _iter_encode_batches(
    modality: str,
    items: list[tuple[str, MultiModalKwargsItem]],
    *,
    device: torch.device,
    pin_memory: bool,
) -> Iterator[tuple[str, int, BatchedTensorInputs]]:
    """Group items into encoder calls; video goes one item at a time.

    One video already spans thousands of vision tokens and the edge has no
    encoder budget, so a multi-video forward would size the peak by the whole
    batch.
    """
    from vllm.multimodal.utils import group_and_batch_mm_kwargs

    if modality != "video":
        yield from group_and_batch_mm_kwargs(
            items, device=device, pin_memory=pin_memory
        )
        return

    for item in items:
        yield next(
            group_and_batch_mm_kwargs([item], device=device, pin_memory=pin_memory)
        )


def _embeds_nbytes(embeds: object) -> int:
    """Bytes one cached encoder output holds; unknown shapes count as zero."""
    if isinstance(embeds, torch.Tensor):
        return embeds.numel() * embeds.element_size()
    if isinstance(embeds, (list, tuple)):
        return sum(_embeds_nbytes(item) for item in embeds)
    return 0
