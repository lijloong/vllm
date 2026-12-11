# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""LwdEdgeScheduler 覆写契约测试: 覆写方法必须与原生 Scheduler 调用点的
返回元数一致, 锁死上游 sync 后覆写漏改的回归形态 (5 元组解包失败)。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm.config.multimodal import MultiModalConfig
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_scheduler import (
    LwdEdgeScheduler,
)
from vllm.v1.request import Request


def _mm_request() -> Request:
    return Request(
        "mm-req",
        prompt_token_ids=[1] * 600,
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="image-hash",
                mm_position=PlaceholderRange(offset=10, length=576),
            )
        ],
    )


def test_encoder_passthrough_matches_native_unpacking() -> None:
    """Regression: upstream #59942 extended the native call site to unpack
    five values (duplicate_encoder_inputs); the edge passthrough kept
    returning a 4-tuple, so every multimodal prefill crashed the engine
    core with "not enough values to unpack (expected 5, got 4)"."""
    request = _mm_request()
    assert request.has_encoder_inputs

    scheduler = object.__new__(LwdEdgeScheduler)
    (
        encoder_inputs_to_schedule,
        num_new_tokens,
        new_encoder_compute_budget,
        external_load_encoder_input,
        duplicate_encoder_inputs,
    ) = scheduler._try_schedule_encoder_inputs(
        request, 0, 600, 1024, shift_computed_tokens=1
    )

    assert encoder_inputs_to_schedule == []
    assert num_new_tokens == 600
    assert new_encoder_compute_budget == 1024
    assert external_load_encoder_input == []
    assert duplicate_encoder_inputs == []


def _mm_request_with(modality: str) -> Request:
    return Request(
        f"{modality}-req",
        prompt_token_ids=[1] * 16,
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality=modality,
                identifier=f"{modality}-hash",
                mm_position=PlaceholderRange(offset=0, length=8),
            )
        ],
    )


def _mm_scheduler(
    pruning_rate: float = 0.0,
    *,
    architecture: str = "Qwen3_5ForConditionalGeneration",
    method: str = "evs",
    use_v2_model_runner: bool = False,
) -> LwdEdgeScheduler:
    scheduler = object.__new__(LwdEdgeScheduler)
    scheduler.vllm_config = SimpleNamespace(
        use_v2_model_runner=use_v2_model_runner,
        model_config=SimpleNamespace(
            architecture=architecture,
            multimodal_config=MultiModalConfig(
                video_pruning_rate=pruning_rate,
                video_pruning_method=method,
            ),
        ),
    )
    return scheduler


def test_mm_allowlist_accepts_video_and_rejects_audio() -> None:
    """Video carries its own media hash and mrope path; audio is unadapted."""
    scheduler = _mm_scheduler()

    scheduler._lwd_validate_mm_request(_mm_request_with("image"))
    scheduler._lwd_validate_mm_request(_mm_request_with("video"))

    with pytest.raises(ValueError, match="image and video"):
        scheduler._lwd_validate_mm_request(_mm_request_with("audio"))


def test_evs_video_bypasses_prefix_reads() -> None:
    """Replayed video rows carry no encoder output to rebuild their positions."""
    scheduler = _mm_scheduler(pruning_rate=0.5)
    video = _mm_request_with("video")
    image = _mm_request_with("image")

    scheduler._lwd_validate_mm_request(video)
    scheduler._lwd_validate_mm_request(image)

    assert video.skip_reading_prefix_cache
    assert not image.skip_reading_prefix_cache


@pytest.mark.parametrize(
    "scheduler",
    [
        _mm_scheduler(
            pruning_rate=0.5, architecture="Glm5NextForConditionalGeneration"
        ),
        _mm_scheduler(pruning_rate=0.5, method="vidcom2"),
        _mm_scheduler(pruning_rate=0.5, use_v2_model_runner=True),
    ],
)
def test_evs_rejects_unsupported_runtime(scheduler: LwdEdgeScheduler) -> None:
    with pytest.raises(ValueError, match="supports EVS only"):
        scheduler._lwd_validate_mm_request(_mm_request_with("video"))


def _prefix_scheduler() -> LwdEdgeScheduler:
    scheduler = object.__new__(LwdEdgeScheduler)
    scheduler._lwd_prefix_hash_block_size = 0
    scheduler._lwd_prefix_hits = {}
    return scheduler


def _prefix_request() -> Request:
    return Request(
        "hit-req",
        prompt_token_ids=[1] * 64,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
    )


def test_prefix_hit_is_reported_as_cached_tokens() -> None:
    """The cloud's reserved prefix must reach the client usage counters.

    The edge owns no KV cache, so without this the API server reports
    cached_tokens=0 for every request that reused the cloud's prefix.
    """
    scheduler = _prefix_scheduler()
    request = _prefix_request()

    assert scheduler.lwd_edge_prefix_ready(request, 32)
    stats = scheduler._lwd_take_prefill_stats(request)

    assert stats is not None
    assert stats.num_prompt_tokens == 64
    assert stats.num_cached_tokens == 32
    assert stats.num_computed_tokens == 32
    # Reported once: later outputs of the same request carry no stats.
    assert scheduler._lwd_take_prefill_stats(request) is None


def test_no_prefix_hit_reports_no_prefill_stats() -> None:
    scheduler = _prefix_scheduler()
    request = _prefix_request()

    assert scheduler.lwd_edge_prefix_ready(request, 0)
    assert scheduler._lwd_take_prefill_stats(request) is None


def test_settle_drops_a_pending_prefix_hit() -> None:
    """An aborted request must not leak its recorded hit."""
    scheduler = _prefix_scheduler()
    scheduler._lwd_dp_of_settling = lambda _request_id: None
    request = _prefix_request()
    assert scheduler.lwd_edge_prefix_ready(request, 32)

    scheduler._lwd_settle_request(request.request_id)

    assert scheduler._lwd_prefix_hits == {}
