# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Client-side video-to-images sampling for LWD comparison baselines.

The LWD edge-cloud link natively carries video media. This module is not wired
into the engine, API server or edge scheduler: callers own the conversion and
use these helpers to build an image-only request for token and quality
comparisons against the native video path. Sampling stays outside the engine,
so the resulting request follows the ordinary image hashing and MM-ABI path.
``LwdFrameSamplingPolicy`` is the whole knob set of that conversion and belongs
in the request log: it decides how many vision tokens the request costs.
"""

import base64
import io
import math
from dataclasses import dataclass

import numpy.typing as npt
import torch
from PIL import Image

from vllm.multimodal.video import VideoBackend, rescale_video_size
from vllm.multimodal.video_decoders import VideoDecoderBackend


@dataclass(frozen=True)
class LwdFrameSamplingPolicy:
    """How one video becomes a multi-image request.

    Attributes:
        num_frames: Frames to sample uniformly across the video.
        max_pixels: Per-frame pixel ceiling applied after decoding; ``None``
            keeps the decoded resolution. Frames are the image modality, so
            every frame costs ``height * width / merge_size**2`` vision tokens.
        backend: Video decoding backend, matching ``--media-io-kwargs``.
        image_format: Pillow format the frames are encoded to.

    """

    num_frames: int = 8
    max_pixels: int | None = None
    backend: VideoDecoderBackend = "opencv"
    image_format: str = "JPEG"

    def __post_init__(self) -> None:
        if self.num_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {self.num_frames}")
        if self.max_pixels is not None and self.max_pixels < 1:
            raise ValueError(f"max_pixels must be >= 1, got {self.max_pixels}")


def lwd_sample_video_frames(data: bytes, policy: LwdFrameSamplingPolicy) -> npt.NDArray:
    """Decode ``data`` into uniformly sampled frames of shape ``(N, H, W, C)``.

    Args:
        data: Raw video bytes.
        policy: Sampling policy; ``num_frames`` is an upper bound, a shorter
            video yields all of its frames.

    Returns:
        Host frames, already downscaled to ``policy.max_pixels``.

    """
    frames, _ = VideoBackend.load_bytes(
        data,
        num_frames=policy.num_frames,
        backend=policy.backend,
    )
    if isinstance(frames, torch.Tensor):
        # GPU decoding codecs hand back device tensors.
        frames = frames.cpu().numpy()
    return _bound_frame_pixels(frames, policy.max_pixels)


def lwd_frames_to_data_urls(
    frames: npt.NDArray, policy: LwdFrameSamplingPolicy
) -> list[str]:
    """Encode frames as ``data:`` URLs for OpenAI ``image_url`` content parts."""
    urls: list[str] = []
    for frame in frames:
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format=policy.image_format)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        urls.append(f"data:image/{policy.image_format.lower()};base64,{encoded}")
    return urls


def lwd_video_to_image_parts(
    data: bytes, policy: LwdFrameSamplingPolicy
) -> list[dict[str, str | dict[str, str]]]:
    """Sample one video into OpenAI ``image_url`` content parts."""
    frames = lwd_sample_video_frames(data, policy)
    return [
        {"type": "image_url", "image_url": {"url": url}}
        for url in lwd_frames_to_data_urls(frames, policy)
    ]


def _bound_frame_pixels(frames: npt.NDArray, max_pixels: int | None) -> npt.NDArray:
    if max_pixels is None:
        return frames

    _, height, width, _ = frames.shape
    if height * width <= max_pixels:
        return frames

    return rescale_video_size(frames, math.sqrt(max_pixels / (height * width)))
