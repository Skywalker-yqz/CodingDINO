# SPDX-License-Identifier: Apache-2.0
"""Batched relative-depth inference and median/MAD-normalized image agreement."""

import math
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field


class RewardInfrastructureError(RuntimeError):
    """A score could not be measured; never convert this to a policy failure."""


class DepthConfig(BaseModel, extra="forbid"):
    """Learner-side Depth Anything V2 model using its pinned DPT processor."""

    model: Path
    epsilon: float = Field(default=1e-6, gt=0, allow_inf_nan=False)
    batch_size: int = Field(default=32, ge=1, le=128)


def depth_agreement(
    reference: np.ndarray,
    generated: np.ndarray,
    *,
    epsilon: float,
    mask: np.ndarray | None = None,
) -> float:
    """Compare raw floating depths on M; scale is mean absolute deviation."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(generated, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape or not math.isfinite(epsilon) or epsilon <= 0:
        raise RewardInfrastructureError(
            "Depth maps require matching 2D shapes and positive finite epsilon"
        )
    selected = (
        np.ones(a.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    )
    if selected.shape != a.shape or not selected.any():
        raise RewardInfrastructureError(
            "Depth mask must match the maps and be nonempty"
        )
    a, b = a[selected], b[selected]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise RewardInfrastructureError("Nonfinite depth in the scoring mask")
    a, b = a - np.median(a), b - np.median(b)
    a /= np.mean(np.abs(a)) + epsilon
    b /= np.mean(np.abs(b)) + epsilon
    return float(np.clip(1 - 0.5 * np.mean(np.abs(a - b)), 0, 1))


class DepthScorer:
    """Infer raw FP32 depth in bounded microbatches, resize to canvas, and compare."""

    def __init__(self, config: DepthConfig, device: str) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.config = config
        self.device = device
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(
            str(config.model), local_files_only=True, use_fast=False
        )
        self.model = AutoModelForDepthEstimation.from_pretrained(
            str(config.model), local_files_only=True, dtype=torch.float32
        ).to(device)
        self.model.eval().requires_grad_(False)

    def similarities(self, pairs: list[tuple[Image.Image, Image.Image]]) -> list[float]:
        if not pairs:
            return []
        for reference, generated in pairs:
            if reference.size != generated.size:
                raise RewardInfrastructureError("Depth image canvases differ")

        flat_images: list[Image.Image] = []
        target_sizes: list[tuple[int, int]] = []
        for reference, generated in pairs:
            flat_images.append(reference.convert("RGB"))
            flat_images.append(generated.convert("RGB"))
            target_sizes.extend([reference.size[::-1], generated.size[::-1]])

        depth_maps: list[np.ndarray] = []
        step = max(2, self.config.batch_size)
        for start in range(0, len(flat_images), step):
            chunk = flat_images[start : start + step]
            sizes = target_sizes[start : start + step]
            inputs = self.processor(images=chunk, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                predicted = self.model(**inputs).predicted_depth
                if len(set(sizes)) == 1:
                    resized = self.torch.nn.functional.interpolate(
                        predicted.unsqueeze(1),
                        size=sizes[0],
                        mode="bicubic",
                        align_corners=False,
                    )[:, 0]
                    for idx in range(resized.shape[0]):
                        depth_maps.append(resized[idx].cpu().numpy())
                else:
                    for idx, hw in enumerate(sizes):
                        one = self.torch.nn.functional.interpolate(
                            predicted[idx : idx + 1].unsqueeze(1),
                            size=hw,
                            mode="bicubic",
                            align_corners=False,
                        )[0, 0]
                        depth_maps.append(one.cpu().numpy())

        return [
            depth_agreement(
                depth_maps[2 * i], depth_maps[2 * i + 1], epsilon=self.config.epsilon
            )
            for i in range(len(pairs))
        ]
