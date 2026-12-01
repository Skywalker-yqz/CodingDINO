# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reward encoder selection supporting 4 canonical Vision2Code RL reward profiles."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, model_validator

from vision2code_agentic_rl.rewards.depth import DepthConfig

ENCODER_ALIASES = {
    "dinov2": "dinov2_l",
    "dinov3": "dinov3_l",
    "dino_v2_v3_half": "mixed_50_50",
    "dino_v2_v3_depth_third": "mixed_depth_3d",
}


class VisionRewardConfig(BaseModel, extra="forbid"):
    encoder: Literal["dinov2_l", "dinov3_l", "mixed_50_50", "mixed_depth_3d"] = (
        "dinov2_l"
    )
    dinov3_model: Path | None = None
    depth: DepthConfig | None = None
    depth_scope: Literal["3d_only", "all"] = "3d_only"

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("encoder") in ENCODER_ALIASES:
            return {**data, "encoder": ENCODER_ALIASES[data["encoder"]]}
        return data

    @model_validator(mode="after")
    def require_selected_model(self) -> "VisionRewardConfig":
        if self.encoder != "dinov2_l" and self.dinov3_model is None:
            raise ValueError("DINOv3-L and mixed rewards require dinov3_model")
        if self.encoder == "dinov2_l" and self.dinov3_model is not None:
            raise ValueError("The DINOv2-L reward does not use dinov3_model")
        if (self.encoder == "mixed_depth_3d") != (self.depth is not None):
            raise ValueError("Only mixed_depth_3d requires a depth model")
        return self

    def require_dinov3_model(self) -> Path:
        if self.dinov3_model is None:
            raise ValueError("This reward requires a DINOv3-L model")
        return self.dinov3_model
