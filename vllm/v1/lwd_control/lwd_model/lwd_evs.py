# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""LWD capability gate for multimodal-pruning positions on the UP link."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

LWD_EVS_POSITION_DIMS = 3
LWD_EVS_POSITION_CHANNELS = 5
LWD_EVS_POSITION_BYTES_PER_TOKEN = LWD_EVS_POSITION_DIMS * 8
_LWD_EVS_ARCHITECTURES = frozenset({"Qwen3_5ForConditionalGeneration"})


def lwd_evs_requested(vllm_config: VllmConfig) -> bool:
    """Whether the served model is configured to prune video tokens."""
    mm_config = vllm_config.model_config.multimodal_config
    return mm_config is not None and mm_config.is_multimodal_pruning_enabled()


def lwd_evs_positions_enabled(vllm_config: VllmConfig) -> bool:
    """Whether LWD carries dynamic M-RoPE positions on every UP chunk.

    The first implementation is intentionally limited to the Qwen3.5 LWD
    edge model and the V1 cloud runner, whose host staging owns the aux
    frame. Other architectures and MRV2 stay fail-fast at admission.
    """
    if vllm_config.use_v2_model_runner or not lwd_evs_requested(vllm_config):
        return False
    mm_config = vllm_config.model_config.multimodal_config
    assert mm_config is not None
    spec = mm_config.get_video_pruning_spec()
    return (
        vllm_config.model_config.architecture in _LWD_EVS_ARCHITECTURES
        and spec is not None
        and spec[0] == "evs"
    )
