# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified Vision2Code Harness v1 configuration (160k default, append-only context)."""

import json
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator


class EfficiencyConfig(BaseModel, extra="forbid"):
    enabled: bool = True
    history_rounds: int = Field(default=6, ge=1)
    visual_rounds: int = Field(default=1, ge=1)
    source_snapshot_chars: int = Field(default=65536, ge=1024)
    draft_after_calls: int = Field(default=8, ge=1)
    truncation_retry_tokens: int = Field(default=8192, ge=2)
    readonly_streak: int = Field(default=4, ge=1)
    completion_warning_calls: int = Field(default=4, ge=1)
    completion_warning_output_tokens: int = Field(default=8192, ge=1)
    submission_reserve_tokens: int = Field(default=2048, ge=1)
    submission_trigger_context_tokens: int = Field(default=6144, ge=1)
    externalize_trace_images: bool = True
    render_comparison: bool = True
    compact_tool_feedback: bool = True
    feedback_diagnostic_limit: int = Field(default=5, ge=1)


class Vision2CodeConfig(BaseModel, extra="forbid"):
    """Single canonical Vision2Code Harness v1 schema (append-only history, 160k default)."""

    harness_version: Literal["vision2code_harness_v1"] = "vision2code_harness_v1"
    agent: Literal["codex"] = "codex"
    max_model_calls: int = Field(default=100, ge=1)
    max_tool_calls: int = Field(default=100, ge=1)
    max_renders: int = Field(default=6, ge=1)
    max_output_tokens: int = Field(default=163840, ge=1)
    max_turn_tokens: int = Field(default=16384, ge=1)
    context_tokens: int = Field(default=163840, ge=1024)
    wall_seconds: int | None = Field(default=None, ge=1)
    context_tokenizer: Path | None = None
    temperature: float = Field(default=1.0, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    thinking: bool = False
    model_family: Literal["qwen", "deepseek_v41"] = "qwen"
    qwen_reasoning_effort: Literal["low", "medium", "xhigh"] | None = None
    deepseek_reasoning_effort: int = Field(default=25, ge=1, le=99)
    thinking_budget_tokens: int = Field(default=4096, ge=0)
    context_budget_source: Literal["local_bound", "vllm"] = "local_bound"
    max_unsubmitted_prose_corrections: Literal[0] = 0
    first_render_warning_context_tokens: int | None = Field(default=65536, ge=1)

    # Video & observation controls
    video_frames: int = Field(default=8, ge=2, le=32)
    video_fps: float | None = Field(default=2.0, gt=0, le=30)
    video_max_frames: int = Field(default=128, ge=2, le=256)
    video_max_side: int = Field(default=512, ge=64, le=2048)
    video_input_max_edge: int = Field(default=768, ge=128, le=768)
    video_initial_attachment: Literal["timeline", "scoring_frames"] = "scoring_frames"
    video_frame_labels: bool = True
    video_instruction_delivery: Literal["inline", "read_only"] = "read_only"
    video_detailed_comparison: bool = True

    # Sandbox & execution runtime profiles
    shell_base: Path
    runtime_profiles: dict[str, Any]
    task_profiles: dict[str, str]
    threejs_asset: Path | None = None
    use_geometry_helpers: bool = True
    candidate_visual_review: bool = False
    efficiency: EfficiencyConfig = Field(default_factory=EfficiencyConfig)

    # Video2Blender closeout controls
    closeout_context_tokens: int | None = Field(default=None, ge=1)
    closeout_feedback_tokens: int = Field(default=16384, ge=1)
    closeout_max_turn_tokens: int = Field(default=16384, ge=1)

    @property
    def submission_reserve_tokens(self) -> int:
        return self.efficiency.submission_reserve_tokens + (
            self.thinking_budget_tokens if self.thinking else 0
        )

    def can_recover_truncation(self, calls: int, output_tokens: int) -> bool:
        """Keep truncated text without a tool call terminal in append-only v1."""
        return False

    @model_validator(mode="after")
    def validate_harness_invariants(self) -> Self:
        if self.model_family == "deepseek_v41" and self.context_tokenizer is None:
            raise ValueError(
                "DeepSeek requires its checkpoint tokenizer and reference encoder"
            )
        if self.context_budget_source == "vllm" and (
            self.model_family != "qwen"
            or not self.efficiency.enabled
            or self.closeout_context_tokens is not None
        ):
            raise ValueError(
                "vLLM context budgeting requires Qwen append-only context without forced closeout"
            )
        if self.closeout_context_tokens is None:
            return self
        if not self.efficiency.enabled:
            raise ValueError("Closeout requires efficiency.enabled")
        if self.closeout_max_turn_tokens < self.submission_reserve_tokens:
            raise ValueError(
                "Closeout generation cap must cover thinking and the finish action"
            )
        minimum = (
            2 * self.submission_reserve_tokens
            + self.closeout_feedback_tokens
            + self.closeout_max_turn_tokens
        )
        if not minimum <= self.closeout_context_tokens < self.context_tokens:
            raise ValueError(
                "Closeout context threshold must reserve generation, tool feedback and finish below the total context limit"
            )
        return self

    def gateway_limits(self) -> dict[str, Any]:
        return dict(
            max_tool_calls=self.max_tool_calls,
            max_executions=self.max_renders,
            max_renders=self.max_renders,
            shell_base=str(self.shell_base),
            quality_stop={"enabled": False},
            initial_environment=False,
            render_comparison=self.efficiency.enabled
            and self.efficiency.render_comparison,
            compact_tool_feedback=self.efficiency.enabled
            and self.efficiency.compact_tool_feedback,
            video_detailed_comparison=self.video_detailed_comparison,
            candidate_visual_review=False,
            video_input_max_edge=self.video_input_max_edge,
            video_preprocessing={
                "max_duration_seconds": 3600,
                "initial_attachment": self.video_initial_attachment,
            },
        )


def load_config(path: Path) -> Vision2CodeConfig:
    """Load and validate a Vision2CodeConfig JSON/YAML file."""
    text = Path(path).read_text()
    if Path(path).suffix in {".yaml", ".yml"}:
        import yaml

        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    config = Vision2CodeConfig.model_validate(raw)
    # Bind host resources before passing the profile to a worker with a different cwd.
    config.shell_base = config.shell_base.absolute()
    if config.threejs_asset is not None:
        config.threejs_asset = config.threejs_asset.absolute()
    if config.context_tokenizer is not None:
        config.context_tokenizer = config.context_tokenizer.absolute()
    for profile in config.runtime_profiles.values():
        for key in ("base", "render_base"):
            if key in profile:
                profile[key] = str(Path(profile[key]).absolute())
        blender = profile.get("config", {})
        if "jail" in blender:
            blender["jail"] = str(Path(blender["jail"]).absolute())
    return config


__all__ = ["EfficiencyConfig", "Vision2CodeConfig", "load_config"]
