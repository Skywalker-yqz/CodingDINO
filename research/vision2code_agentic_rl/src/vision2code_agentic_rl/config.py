# SPDX-License-Identifier: Apache-2.0
"""Shared runtime and numerical guard configuration for Vision2Code RL."""

import os
from pathlib import Path

from pydantic import BaseModel, Field


class LogprobGuardConfig(BaseModel, extra="forbid"):
    """Bounds for raw generation vs learner logprob parity checks."""

    max_abs_error: float = Field(default=5.0, gt=0)
    max_sequence_mult_prob_error: float = Field(default=1.1, gt=1)
    max_capture_bytes: int = Field(
        default=64 * 1024**2,
        ge=1024,
        le=64 * 1024**2,
        description="Maximum bytes per archive file; larger inputs are losslessly sharded",
    )


def _default_model_path() -> Path:
    return Path(os.environ.get("QWEN27B_MODEL_PATH") or "./models/Qwen3.5-27B")


class ExperimentConfig(BaseModel, extra="forbid"):
    """Task-scoped storage root for runtime and refit audit artifacts."""

    model_path: Path = Field(default_factory=_default_model_path)
    experiments_root: Path = Field(
        default_factory=lambda: Path(os.environ.get("V2C_EXPERIMENTS_ROOT", "./outputs"))
    )
    logprob_guard: LogprobGuardConfig = Field(default_factory=LogprobGuardConfig)

    @property
    def task_storage_root(self) -> Path:
        override = os.environ.get("V2C_TASK_STORAGE_ROOT") or os.environ.get(
            "SVG_TASK_STORAGE_ROOT"
        )
        if override:
            return Path(override)
        return self.experiments_root / "vision2code_agentic_v1"
