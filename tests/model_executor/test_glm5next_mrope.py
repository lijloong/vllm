# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""M-RoPE positions of GLM-5.3-Flash without weights.

LWD's ``LwdMropeModelFamily`` resolves ``_get_mrope_input_positions`` off the
model *class* and calls it with ``input_tokens`` / ``mm_features`` / ``config``
keywords, because the edge computes the whole prompt's positions at admission
and has no model instance. GLM only exposed the instance method
``get_mrope_input_positions``, so every GLM multimodal request was rejected
there. The checks below cover that class-level contract plus the image, video
and failure branches of the grid walk.
"""

import pytest
import torch
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
from vllm.model_executor.models.glm5next.common.model import (
    Glm5NextForConditionalGeneration,
)

from vllm.model_executor.models.glm4_1v import Glm4vForConditionalGeneration
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)

MERGE_SIZE = 2
GRID_H = 4
GRID_W = 6
TOKENS_PER_FRAME = GRID_H // MERGE_SIZE * GRID_W // MERGE_SIZE


@pytest.fixture(scope="module")
def hf_config() -> Glm5NextConfig:
    config = Glm5NextConfig()
    assert config.vision_config.spatial_merge_size == MERGE_SIZE
    return config


def _feature(
    modality: str,
    grid_thw: tuple[int, int, int],
    mm_position: PlaceholderRange,
) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {
                f"{modality}_grid_thw": MultiModalFieldElem(
                    data=torch.tensor(grid_thw),
                    field=None,
                ),
            }
        ),
        modality=modality,
        identifier="DUMMY",
        mm_position=mm_position,
    )


def _positions(
    hf_config: Glm5NextConfig,
    input_tokens: list[int],
    mm_features: list[MultiModalFeatureSpec],
) -> tuple[torch.Tensor, int]:
    """Call the class-level entry point the way LWD does."""
    fn = getattr(Glm5NextForConditionalGeneration, "_get_mrope_input_positions", None)
    assert fn is not None, "LWD cannot resolve GLM M-RoPE positions"
    return fn(
        input_tokens=input_tokens,
        mm_features=mm_features,
        config=hf_config,
    )


def test_class_level_entry_point_is_shared_with_glm4v() -> None:
    """The static helpers live on the GLM-4.1V base both wrappers inherit."""
    assert (
        Glm5NextForConditionalGeneration._get_mrope_input_positions
        is Glm4vForConditionalGeneration._get_mrope_input_positions
    )


def test_image_positions(hf_config: Glm5NextConfig) -> None:
    prefix, suffix = 2, 1
    length = prefix + TOKENS_PER_FRAME + suffix
    feature = _feature(
        "image",
        (1, GRID_H, GRID_W),
        PlaceholderRange(offset=prefix, length=TOKENS_PER_FRAME),
    )

    positions, delta = _positions(hf_config, list(range(length)), [feature])

    assert positions.shape == (3, length)
    assert positions.tolist() == [
        [0, 1, 2, 2, 2, 2, 2, 2, 5],
        [0, 1, 2, 2, 2, 3, 3, 3, 5],
        [0, 1, 2, 3, 4, 2, 3, 4, 5],
    ]
    assert delta == 5 + 1 - length


def test_video_positions_with_per_frame_ranges(hf_config: Glm5NextConfig) -> None:
    """GLM video placeholders interleave timestamp tokens between frames.

    The placeholder carries one embed range per frame, so each frame is its
    own ``t=1`` grid and the timestamp tokens advance as text positions.
    """
    gap = 2
    is_embed = torch.tensor(
        [False]
        + [True] * TOKENS_PER_FRAME
        + [False] * gap
        + [True] * TOKENS_PER_FRAME
        + [False]
    )
    length = int(is_embed.numel())
    feature = _feature(
        "video",
        (2, GRID_H, GRID_W),
        PlaceholderRange(offset=0, length=length, is_embed=is_embed),
    )

    positions, delta = _positions(hf_config, list(range(length)), [feature])

    assert positions.shape == (3, length)
    assert positions.tolist() == [
        [0, 1, 1, 1, 1, 1, 1, 4, 5, 6, 6, 6, 6, 6, 6, 9],
        [0, 1, 1, 1, 2, 2, 2, 4, 5, 6, 6, 6, 7, 7, 7, 9],
        [0, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7, 8, 6, 7, 8, 9],
    ]
    assert delta == 9 + 1 - length


def test_video_positions_with_single_range(hf_config: Glm5NextConfig) -> None:
    """A placeholder without an embed mask is one ``t``-deep grid."""
    prefix = 1
    length = prefix + 2 * TOKENS_PER_FRAME
    feature = _feature(
        "video",
        (2, GRID_H, GRID_W),
        PlaceholderRange(offset=prefix, length=2 * TOKENS_PER_FRAME),
    )

    positions, delta = _positions(hf_config, list(range(length)), [feature])

    assert positions.shape == (3, length)
    assert positions.tolist() == [
        [0] + [1] * TOKENS_PER_FRAME + [2] * TOKENS_PER_FRAME,
        [0] + [1, 1, 1, 2, 2, 2] * 2,
        [0] + [1, 2, 3, 1, 2, 3] * 2,
    ]
    assert delta == 3 + 1 - length


def test_unsupported_modality_is_rejected(hf_config: Glm5NextConfig) -> None:
    feature = _feature(
        "audio",
        (1, GRID_H, GRID_W),
        PlaceholderRange(offset=0, length=TOKENS_PER_FRAME),
    )

    with pytest.raises(ValueError, match="Unsupported modality"):
        _positions(hf_config, list(range(TOKENS_PER_FRAME)), [feature])


def test_multi_frame_image_is_rejected(hf_config: Glm5NextConfig) -> None:
    feature = _feature(
        "image",
        (2, GRID_H, GRID_W),
        PlaceholderRange(offset=0, length=2 * TOKENS_PER_FRAME),
    )

    with pytest.raises(AssertionError, match="Image must have 1 frame"):
        _positions(hf_config, list(range(2 * TOKENS_PER_FRAME)), [feature])
