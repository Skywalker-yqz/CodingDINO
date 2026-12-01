# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified Vision2Code Harness v1 episode loop with append-only message/image history."""

import asyncio
import base64
import copy
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from litellm import ModelResponse
from openhands.agenthub.codex_agent.codex_agent import CodexAgent
from openhands.controller.state.state import State
from openhands.core.config import AgentConfig, LLMConfig, OpenHandsConfig
from openhands.core.config.condenser_config import NoOpCondenserConfig
from openhands.events.action import (
    AgentFinishAction,
    FunctionCallNotExistsAction,
    MessageAction,
    ValidationFailureAction,
)
from openhands.events.action.codex import CodexReadFileAction
from openhands.events.action.mcp import MCPAction
from openhands.events.action.message import SystemMessageAction
from openhands.events.event import Event, EventSource
from openhands.events.observation import ErrorObservation
from openhands.events.observation.mcp import MCPObservation
from openhands.events.serialization.event import event_to_dict
from openhands.llm.llm_registry import LLMRegistry

from vision2code.agents.video_input import initial_images, instructions
from vision2code.core.types import Artifact, Blob, Task
from vision2code.harness import Harness
from vision2code_agentic_rl.gym.tokens import is_gym_context_overflow
from vision2code_agentic_rl.harness.common.openhands_events import (
    VisionImageObservation,
    VisionRejectedToolAction,
    gym_messages,
)
from vision2code_agentic_rl.harness.common.repetition import RepeatedToolCalls
from vision2code_agentic_rl.harness.common.server_context import ServerContextLimit

from .config import Vision2CodeConfig
from .efficiency import QwenContextBound, TraceWriter
from .feedback import FEEDBACK_PROTOCOL as BASE_FEEDBACK_PROTOCOL
from .tools import Vision2CodeTools
from .video_context import label_video_frames
from .video_inputs import VideoInputs

FEEDBACK_PROTOCOL = BASE_FEEDBACK_PROTOCOL.replace(
    "Successful render lists the newest candidate; earlier candidate indices remain usable and are included in history snapshots. ",
    "Render executes and verifies current code. Paths such as render.png and render_1.png address "
    "the latest rendered frames; revision identifies their source version. Editing requires a fresh render before finish. ",
)


class EpisodeLimit(RuntimeError):
    pass


def image_url(store: Any, blob: Blob) -> str:
    return f"data:{blob.media_type};base64," + base64.b64encode(store.read(blob)).decode()


def trace_safe_action(action: Event) -> Event:
    """Keep malformed read offsets from crashing OpenHands' message property."""
    if not isinstance(action, CodexReadFileAction) or isinstance(
        action.offset, (int, float)
    ):
        return action
    metadata = action.tool_call_metadata
    sampled = (
        next(
            (
                call
                for call in (metadata.model_response.choices[0].message.tool_calls or [])
                if call.id == metadata.tool_call_id
            ),
            None,
        )
        if metadata
        else None
    )
    replacement = MCPAction(
        name=metadata.function_name if metadata else "read_file",
        arguments=json.loads(sampled.function.arguments) if sampled else {},
    )
    replacement.tool_call_metadata = metadata
    replacement.response_id = action.response_id
    return replacement


class Vision2CodeAgent(CodexAgent):
    VERSION = "vision2code_harness_v1"
    sandbox_plugins = []

    def __init__(self, config: Any, registry: Any, gateway: Vision2CodeTools) -> None:
        self.gateway = gateway
        super().__init__(config, registry)
        self.mcp_tools = {t["function"]["name"]: t for t in self.tools}

    def _get_tools(self) -> list[dict[str, Any]]:
        return self.gateway.declarations()

    def get_system_message(self) -> SystemMessageAction:
        task = self.gateway.task
        artifact = self.gateway.store.json(self.gateway.workspace.current, Artifact)
        output_format = "pythoncode" if task.task_type == "chart" else task.task_type
        message = self.prompt_manager.get_system_message(
            cli_mode=self.config.cli_mode,
            input_modality=task.input_modality,
            output_format=output_format,
            entrypoint=artifact.entrypoint,
        )
        action = SystemMessageAction(
            content=message, tools=self.tools, agent_class=self.name
        )
        action._source = EventSource.AGENT
        return action

    def _get_messages(self, events: Any, initial_user_message: Any) -> list[Any]:
        messages = super()._get_messages(events, initial_user_message)
        self.llm.format_messages_for_llm(messages)
        if self.llm.vision_is_active():
            for message in messages:
                message.force_string_serializer = False
        return messages

    def response_to_actions(self, response: Any) -> list[Any]:
        message = response.choices[0].message
        truncated = response.choices[0].finish_reason == "length"
        if truncated and not message.tool_calls:
            raise EpisodeLimit("truncated_generation")
        if not message.content and not message.tool_calls:
            raise EpisodeLimit("empty_model_response")
        actions = super().response_to_actions(response)
        if truncated:
            for index, action in enumerate(actions):
                replacement = VisionRejectedToolAction(
                    name=action.tool_call_metadata.function_name,
                    arguments={},
                    rejection=(
                        "Generation was truncated at the per-response output-token limit. "
                        "This tool call was NOT executed; source files are unchanged. "
                        "Retry with smaller incremental patches or a concise complete first draft, "
                        "then refine it. Do not repeat the same oversized command."
                    ),
                )
                replacement.tool_call_metadata = action.tool_call_metadata
                replacement.response_id = action.response_id
                actions[index] = replacement
        return actions


class ModelClient:
    """Append-only context manager preserving contiguous native prefixes."""

    def __init__(
        self,
        call: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
        model: str,
        config: Vision2CodeConfig,
        root: Path,
        seed: int,
        gateway: Vision2CodeTools,
    ) -> None:
        schema = (
            type(config) if isinstance(config, Vision2CodeConfig) else Vision2CodeConfig
        )
        self.config = schema.model_validate(config.model_dump())
        self.call = call
        self.model = model
        self.root = root
        self.seed = seed
        self.gateway = gateway
        self.calls = 0
        self.output_tokens = 0
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.consecutive_truncations = 0
        self.model_seconds = 0.0
        self.trace_seconds = 0.0
        self.started = time.monotonic()
        self.first_render_reminder_active = False
        self.first_render_completed = False
        self.reasoning_by_tool_call: dict[str, str] = {}
        self.native_history: list[dict[str, Any]] = []
        self.request_history: list[dict[str, Any]] = []
        self.tool_history: list[dict[str, Any]] | None = None
        self.closing = False
        self.sampled_prefix_tokens = 0
        self.pending_reasoning: str | None = None

        self.context_bound: Any = QwenContextBound()
        self.context_counter_identity: dict[str, Any] = {
            "method": "utf8_bytes_and_qwen_visual_bound"
        }
        if self.config.model_family == "deepseek_v41":
            from .deepseek import DeepSeekContextBound

            self.context_bound = DeepSeekContextBound(
                self.config.context_tokenizer,
                self.config.thinking,
                self.config.deepseek_reasoning_effort,
            )
            self.context_counter_identity = {
                "method": "deepseek_v41_reference_text_and_max_visual_bound",
                "assets": self.context_bound.identity,
            }
        elif self.config.efficiency.enabled and self.config.context_tokenizer is not None:
            from .context import QwenTokenizerContextBound

            self.context_bound = QwenTokenizerContextBound(
                self.config.context_tokenizer, self.config.thinking
            )
            self.context_counter_identity = {
                "method": "qwen_chat_tokenizer_with_visual_protocol_margin",
                "assets": self.context_bound.identity,
            }

        self.server_context_budget = self.config.context_budget_source == "vllm"
        if self.server_context_budget:
            self.context_counter_identity = dict(
                self.context_counter_identity,
                method="vllm_actual_usage_and_server_context_limit",
                local_estimate_is_hard_stop=False,
            )

        self.trace = TraceWriter(
            root,
            self.config.efficiency.enabled
            and self.config.efficiency.externalize_trace_images,
        )
        self.video_inputs = VideoInputs(self.config.video_input_max_edge)
        (root / "completions").mkdir(exist_ok=True)

        original_call = self.call

        async def capture_prefix(parameters: dict[str, Any]) -> dict[str, Any]:
            for attempt in range(3):
                try:
                    response = await original_call(parameters)
                    break
                except ServerContextLimit as error:
                    if not self.server_context_budget:
                        raise
                    audit = dict(
                        call=self.calls + 1,
                        prompt_tokens=error.prompt_tokens,
                        context_tokens=error.context_tokens,
                        exact=error.exact,
                        requested_max_tokens=parameters["max_tokens"],
                        request=parameters,
                    )

                    def save_rejection() -> None:
                        with (self.root / "context_rejections.jsonl").open("a") as s:
                            s.write(
                                json.dumps(self.trace.project(audit), ensure_ascii=False)
                                + "\n"
                            )

                    await asyncio.to_thread(save_rejection)
                    if error.context_tokens != self.config.context_tokens:
                        raise ValueError(
                            "Served vLLM context differs from the configured context budget"
                        ) from error
                    left = self.config.context_tokens - error.prompt_tokens
                    if left <= 0:
                        raise EpisodeLimit("server_context_budget_exhausted") from error
                    if (
                        not error.exact
                        or left >= parameters["max_tokens"]
                        or attempt == 2
                    ):
                        raise RuntimeError(
                            "vLLM rejected a request that should fit its measured context"
                        ) from error
                    parameters["max_tokens"] = left
            else:
                raise RuntimeError("vLLM context adjustment did not converge")

            if is_gym_context_overflow(response):
                audit = dict(
                    call=self.calls + 1,
                    source="gym_unsampled_context_overflow",
                    context_tokens=self.config.context_tokens,
                    request=parameters,
                    response=response,
                    last_measured_prompt_tokens=self.last_prompt_tokens,
                )

                def save_gym_rejection() -> None:
                    with (self.root / "context_rejections.jsonl").open("a") as s:
                        s.write(
                            json.dumps(self.trace.project(audit), ensure_ascii=False)
                            + "\n"
                        )

                await asyncio.to_thread(save_gym_rejection)
                raise EpisodeLimit("server_context_budget_exhausted")

            self.last_completion_tokens = response["usage"]["completion_tokens"]
            choice = response["choices"][0]
            message = choice["message"]
            reasoning = message.get("reasoning")
            if reasoning is None:
                reasoning = message.get("reasoning_content")
            self.pending_reasoning = (
                reasoning if self.config.model_family == "qwen" else None
            )
            prompt = message.get("prompt_token_ids")
            generated = message.get("generation_token_ids")
            if prompt is not None and generated is not None:
                self.sampled_prefix_tokens = len(prompt) + len(generated)
            if (
                choice["finish_reason"] == "length"
                and not message.get("tool_calls")
                and (message.get("content") or reasoning or generated)
            ):
                retained: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.get("content"),
                }
                if reasoning is not None:
                    retained["reasoning_content"] = reasoning
                self.request_history.append(copy.deepcopy(retained))
                self.pending_reasoning = None
            return response

        self.call = capture_prefix

    def turn_token_limit(self) -> int:
        limit = self.config.max_turn_tokens
        if self.config.efficiency.enabled and self.consecutive_truncations:
            retry = self.config.efficiency.truncation_retry_tokens // min(
                2, self.consecutive_truncations
            )
            limit = min(limit, retry)
        if self.config.thinking:
            limit = max(limit, self.config.submission_reserve_tokens)
        return min(limit, self.config.max_turn_tokens)

    def context_count(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> int:
        if self.server_context_budget and self.calls:
            added = messages[len(self.request_history) :]
            if added and added[0]["role"] == "assistant":
                added = added[1:]
            suffix = self.context_bound.count(
                [{"role": "user", "content": ""}, *added], []
            )
            return self.last_prompt_tokens + self.last_completion_tokens + suffix
        bound = self.context_bound.count(messages, tools)
        if self.sampled_prefix_tokens:
            added = messages[len(self.request_history) :]
            if added and added[0]["role"] == "assistant":
                added = added[1:]
            suffix = self.context_bound.count(
                [{"role": "user", "content": ""}, *added], []
            )
            bound = max(bound, self.sampled_prefix_tokens + suffix)
        return bound

    def validate_context_usage(self, usage: dict[str, Any], bound: int | None) -> None:
        if self.server_context_budget:
            if (
                usage["prompt_tokens"] + usage["completion_tokens"]
                > self.config.context_tokens
            ):
                raise EpisodeLimit("server_context_budget_violated")
            return
        c = self.config
        if (
            c.efficiency.enabled
            and c.context_tokenizer is not None
            and (
                bound is None
                or usage["prompt_tokens"] > bound
                or usage["prompt_tokens"] + usage["completion_tokens"]
                > c.context_tokens
            )
        ):
            raise EpisodeLimit("context_tokenizer_accounting_mismatch")

    def request_controls(self) -> dict[str, Any]:
        controls: dict[str, Any] = {}
        if (
            self.config.model_family == "qwen"
            and self.config.thinking
            and self.config.qwen_reasoning_effort is not None
        ):
            template: dict[str, Any] = {
                "enable_thinking": True,
                "preserve_thinking": True,
                "reasoning_effort": self.config.qwen_reasoning_effort,
            }
            controls.update(
                chat_template_kwargs=template,
                thinking_token_budget=self.config.thinking_budget_tokens,
            )
        if (
            self.config.closeout_context_tokens is not None
            and self.gateway.is_video2blender
            and self.closing
            and self.gateway.verified_current_render()
        ):
            controls["tool_choice"] = {
                "type": "function",
                "function": {"name": "finish"},
            }
        return controls

    def first_render_notice(self, context_tokens: int) -> str:
        threshold = self.config.first_render_warning_context_tokens
        if (
            threshold is None
            or self.first_render_completed
            or not (self.first_render_reminder_active or context_tokens > threshold)
        ):
            return ""
        return (
            f" First render is overdue: the input context estimate has exceeded {threshold} tokens "
            "without a successful render. Prioritize getting rendered feedback now. "
            "If runnable source exists, make render your next tool call. Otherwise write a minimal "
            "complete runnable draft now and render it immediately. Defer optional inspection, "
            "extended analysis and polishing until after this first render. If rendering fails, "
            "fix the reported error and retry render. This reminder continues until render succeeds."
        )

    def observe_tool_result(self, name: str, result: dict[str, Any]) -> None:
        if name == "render" and result.get("status") == "ok":
            self.first_render_completed = True
            self.first_render_reminder_active = False

    def budget_notice(self, context_left: int) -> tuple[str, bool]:
        c, e = self.config, self.config.efficiency
        budget: dict[str, Any] = dict(
            model_calls_remaining=c.max_model_calls - self.calls,
            tool_calls_remaining=c.max_tool_calls - self.gateway.state["actions"],
            renders_remaining=c.max_renders - self.gateway.state["render_count"],
            output_tokens_remaining=c.max_output_tokens - self.output_tokens,
            context_tokens_remaining_lower_bound_before_notice=context_left,
            submission_reserve_tokens=c.submission_reserve_tokens,
        )
        if c.wall_seconds is not None:
            budget["seconds_remaining"] = max(
                0, round(c.wall_seconds - (time.monotonic() - self.started))
            )
        thresholds = (
            ("model_calls", budget["model_calls_remaining"], e.completion_warning_calls),
            ("tool_calls", budget["tool_calls_remaining"], e.completion_warning_calls),
            ("renders", budget["renders_remaining"], 1),
            (
                "output_tokens",
                budget["output_tokens_remaining"],
                max(e.completion_warning_output_tokens, c.submission_reserve_tokens),
            ),
            ("context", context_left, e.submission_trigger_context_tokens),
        )
        reasons = [
            name for name, remaining, threshold in thresholds if remaining <= threshold
        ]
        budget["closing_reasons"] = reasons
        notice = (
            "Environment budget (this model call and finish consume these allowances): "
            + json.dumps(budget)
        )
        if self.consecutive_truncations:
            notice += (
                " Previous generation was truncated and its tool call was NOT executed; source is unchanged. "
                f"This retry permits at most {self.turn_token_limit()} output tokens. "
                "Write a smaller complete draft or a focused patch. A complete response restores the normal per-call cap."
            )
        if reasons:
            notice += (
                " Stop discretionary analysis and edits. Finish the current entrypoint if its complete render is valid. "
                "Otherwise reserve a render followed by finish. Render includes execution and reports execution errors. "
                "At zero renders, do not edit: only the unchanged verified current code can be submitted. "
                "Only your explicit finish submits; exhausting a budget never submits automatically."
            )
        if "model_calls" in reasons or "tool_calls" in reasons:
            steps = min(
                budget["model_calls_remaining"], budget["tool_calls_remaining"]
            )
            notice += (
                f" Submission planning: {steps} single-tool steps remain INCLUDING this response. "
                "finish needs 1 step; render then finish needs 2; edit then render then finish needs 3. "
                "A render on the last step leaves no call for finish."
            )
            if steps == 2:
                notice += " Do not edit: finish the verified current version, or render now and finish next."
            elif steps == 1:
                notice += " This is the LAST call. Explicitly finish the already verified current entrypoint."
        if not reasons:
            state = self.gateway.state
            if state["revision"] == 0 and state["actions"] >= e.draft_after_calls:
                notice += (
                    " The entrypoint is still the starter. Next, use a tool to write a complete "
                    "runnable first draft based on the observations so far, then render it. "
                    "Continue implementation rather than ending with a summary."
                )
            elif state["revision"] > 0 and not self.gateway.complete_render(
                state.get("last_render")
            ):
                notice += (
                    " The current source has no successful complete render. Next, render the "
                    "complete declared timeline; fix any execution error before further refinement. "
                    "Selected-time observations alone cannot verify finish."
                )
        return notice, bool(reasons)

    def prepare_context(
        self,
        native: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        turn_limit: int,
        remaining: int,
    ) -> tuple[list[dict[str, Any]], int, int]:
        c = self.config
        if native[: len(self.native_history)] != self.native_history:
            raise EpisodeLimit("context_history_changed")
        if self.tool_history is not None and tools != self.tool_history:
            raise EpisodeLimit("context_tools_changed")
        added = copy.deepcopy(native[len(self.native_history) :])
        if self.pending_reasoning is not None:
            assistants = [
                message for message in added if message["role"] == "assistant"
            ]
            if len(assistants) != 1:
                raise EpisodeLimit("assistant_reasoning_history_mismatch")
            assistants[0]["reasoning_content"] = self.pending_reasoning
        projected = copy.deepcopy(self.request_history) + added
        bound = self.context_count(projected, tools)
        context_left = c.context_tokens - bound
        notice, closing = self.budget_notice(context_left)
        guarded = (
            c.closeout_context_tokens is not None and self.gateway.is_video2blender
        )
        verified = guarded and self.gateway.verified_current_render()
        if guarded:
            output_left = c.max_output_tokens - self.output_tokens
            self.closing = (
                self.closing
                or closing
                or context_left <= c.closeout_context_tokens
                or output_left <= 2 * c.submission_reserve_tokens + turn_limit
            )
            closing = self.closing
            self.gateway.closeout = self.closing
            if self.closing:
                turn_limit = min(turn_limit, c.closeout_max_turn_tokens)
                if verified:
                    turn_limit = min(turn_limit, c.submission_reserve_tokens)
                    notice += (
                        " Finish-only closeout: the current source has a successful complete "
                        "render. Call finish now. No further edits or inspection are allowed."
                    )
                else:
                    notice += (
                        " Closeout: stop optional inspection and refinement. Render the complete "
                        "current timeline next; repair execution errors if needed. A separate "
                        "thinking/finish call and tool feedback are reserved. Only an explicit "
                        "validated finish submits; unverified code is never auto-submitted."
                    )
        if (
            context_left
            <= turn_limit
            + c.submission_reserve_tokens
            + c.efficiency.submission_trigger_context_tokens
        ):
            closing = True
            notice += (
                " Full history is retained. Context space is limited: stop optional inspection "
                "and edits, render if needed and explicitly finish the verified entrypoint. "
                "No automatic submission occurs when context is exhausted."
            )
        first_notice = self.first_render_notice(bound)
        projected.append({"role": "user", "content": notice + first_notice})
        bound = self.context_count(projected, tools)
        output_left = c.max_output_tokens - self.output_tokens
        if guarded:
            finish_only = self.closing and verified
            future_output = 0 if finish_only else c.submission_reserve_tokens
            future_context = (
                0
                if finish_only
                else c.submission_reserve_tokens + c.closeout_feedback_tokens
            )
            output_left -= future_output
            context_left = c.context_tokens - bound - future_context
        else:
            context_left = c.context_tokens - bound
        if not guarded and not closing:
            output_left -= c.submission_reserve_tokens
        required = min(turn_limit, c.submission_reserve_tokens)
        if self.server_context_budget:
            output_left = c.max_output_tokens - self.output_tokens
            if output_left < 1:
                raise EpisodeLimit("model_budget_exhausted")
            remaining = min(turn_limit, output_left)
        elif output_left < required:
            raise EpisodeLimit("model_budget_exhausted")
        elif context_left < required:
            raise EpisodeLimit("context_request_bound_exhausted")
        else:
            remaining = min(turn_limit, output_left, context_left)
        self.first_render_reminder_active = bool(first_notice)
        self.native_history = copy.deepcopy(native)
        self.request_history = copy.deepcopy(projected)
        self.tool_history = copy.deepcopy(tools)
        self.pending_reasoning = None
        return projected, bound, remaining

    async def model_call(
        self, messages: list[Any], tools: list[dict[str, Any]]
    ) -> ModelResponse:
        c = self.config
        if (
            self.calls >= c.max_model_calls
            or self.output_tokens >= c.max_output_tokens
        ):
            raise EpisodeLimit("model_budget_exhausted")
        turn_limit = self.turn_token_limit()
        remaining = min(turn_limit, c.max_output_tokens - self.output_tokens)
        if not c.efficiency.enabled and self.last_prompt_tokens >= c.context_tokens:
            raise EpisodeLimit("context_budget_exhausted")
        native = gym_messages(messages)
        if c.model_family == "deepseek_v41":
            for message in native:
                calls = message.get("tool_calls") or []
                if message["role"] == "assistant" and calls:
                    message["reasoning_content"] = self.reasoning_by_tool_call[
                        calls[0]["id"]
                    ]
        if c.video_frame_labels and c.video_initial_attachment == "scoring_frames":
            if self.gateway is None:
                raise ValueError("Video frame labels require the episode task")
            native = label_video_frames(native, self.gateway.task)
        if self.gateway.task.input_modality == "video":
            native = self.video_inputs.messages(native)
            (self.root / "video_input_preprocessing.json").write_text(
                json.dumps(list(self.video_inputs.records.values()), indent=2)
            )
        native, bound, remaining = self.prepare_context(
            native, tools, turn_limit, remaining
        )
        request: dict[str, Any] = dict(
            model=self.model,
            messages=native,
            tools=tools,
            max_tokens=remaining,
            temperature=c.temperature,
            seed=self.seed + self.calls,
            parallel_tool_calls=c.model_family == "qwen",
            chat_template_kwargs={"enable_thinking": c.thinking},
        )
        if c.top_p is not None:
            request["top_p"] = c.top_p
        if c.model_family == "deepseek_v41":
            request["chat_template_kwargs"] = {"thinking": c.thinking}
            request["reasoning_effort"] = (
                c.deepseek_reasoning_effort / 100 if c.thinking else "none"
            )
        request.update(self.request_controls())
        began = time.monotonic()
        raw = await self.call(request)
        if c.model_family == "deepseek_v41":
            sampled = raw["choices"][0]["message"]
            for tool_call in sampled.get("tool_calls") or []:
                self.reasoning_by_tool_call[tool_call["id"]] = (
                    sampled.get("reasoning_content") or ""
                )
        duration = time.monotonic() - began
        self.model_seconds += duration
        self.calls += 1
        usage = raw["usage"]
        self.output_tokens += usage["completion_tokens"]
        self.last_prompt_tokens = usage["prompt_tokens"]
        self.consecutive_truncations = (
            self.consecutive_truncations + 1
            if raw["choices"][0]["finish_reason"] == "length"
            else 0
        )
        trace_started = time.monotonic()
        record = {
            "request": request,
            "response": raw,
            "model_seconds": duration,
            "input_token_upper_bound": bound,
            "context_counter": self.context_counter_identity,
            "encoding": "external_media_v1" if self.trace.externalize else "inline",
        }
        (self.root / "completions" / f"{self.calls:04d}.json").write_text(
            json.dumps(self.trace.project(record), ensure_ascii=False)
        )
        self.trace_seconds += time.monotonic() - trace_started
        self.validate_context_usage(usage, bound)
        return ModelResponse(**raw)


@dataclass(frozen=True)
class EpisodeRuntime:
    config_type: type
    agent_type: type
    client_type: type
    tools_type: type


async def run_episode(
    *,
    root: Path,
    harness: Harness,
    task_ref: Blob,
    artifact_ref: Blob,
    profile: str,
    call: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    model: str,
    config: Vision2CodeConfig,
    prompt_path: Path,
    seed: int,
    runtime: EpisodeRuntime | None = None,
) -> dict[str, Any]:
    runtime = runtime or EpisodeRuntime(
        Vision2CodeConfig, Vision2CodeAgent, ModelClient, Vision2CodeTools
    )
    config = runtime.config_type.model_validate(config.model_dump())
    root.mkdir(parents=True, exist_ok=False)
    task = harness.store.json(task_ref, Task)
    gateway = await asyncio.to_thread(
        runtime.tools_type,
        harness,
        task_ref,
        artifact_ref,
        root / "tools",
        profile,
        config.gateway_limits(),
    )
    agent_config = AgentConfig(
        enable_prompt_extensions=False,
        enable_jupyter=False,
        enable_browsing=False,
        enable_mcp=False,
        enable_plan_mode=False,
        condenser=NoOpCondenserConfig(),
        system_prompt_path=str(prompt_path),
        system_prompt_long_horizon_path=str(prompt_path),
    )
    oh = OpenHandsConfig(default_agent="CodexAgent")
    oh.set_llm_config(
        LLMConfig(
            model=model,
            custom_llm_provider="openai",
            api_key="unused",
            native_tool_calling=True,
            disable_vision=False,
            max_input_tokens=config.context_tokens,
            max_output_tokens=config.max_turn_tokens,
            log_completions=False,
            caching_prompt=False,
        )
    )
    oh.set_agent_config(agent_config)
    agent = runtime.agent_type(agent_config, LLMRegistry(oh), gateway)
    client = runtime.client_type(call, model, config, root, seed, gateway)
    agent.nemo_gym_client = client
    state = State(session_id=task.id)

    def append(event: Event, source: EventSource) -> None:
        event._id = len(state.history)
        event._source = source
        state.history.append(event)
        with (root / "events.jsonl").open("a") as stream:
            stream.write(
                json.dumps(client.trace.project(event_to_dict(event)), default=str)
                + "\n"
            )

    append(agent.get_system_message(), EventSource.AGENT)
    initial_query = task.query + instructions(gateway)
    initial_query += (
        "\nInspect the overall target and the details needed for a first implementation. "
        "For video, compare representative early, middle, and late frames. "
        "Then write a complete runnable first draft and render it. "
        "Use the rendered comparison to guide further inspection and refinement."
    )
    if config.efficiency.enabled:
        initial_query += (
            "\nExisting starter files (use this exact content when patching):\n"
            + json.dumps(gateway.files(), ensure_ascii=False)
        )
        if config.efficiency.compact_tool_feedback:
            initial_query += "\n" + FEEDBACK_PROTOCOL
    append(
        MessageAction(
            content=initial_query,
            image_urls=[
                image_url(harness.store, b)
                for b in initial_images(gateway, task.images)
            ],
        ),
        EventSource.USER,
    )
    failure = None
    started = time.monotonic()
    client.started = started
    tool_counts: dict[str, int] = {}
    tool_seconds: dict[str, float] = {}
    feedback_seconds = 0.0
    repeated = RepeatedToolCalls()
    submission_mode = None
    rejected_generations = 0
    prose_corrections = 0

    try:
        async with asyncio.timeout(config.wall_seconds):
            while gateway.state["actions"] < config.max_tool_calls:
                action = await agent.step(state)
                metadata = action.tool_call_metadata
                if isinstance(action, AgentFinishAction):
                    replacement = MCPAction(
                        name="finish", arguments={"message": action.final_thought}
                    )
                    replacement.tool_call_metadata = metadata
                    replacement.response_id = action.response_id
                    action = replacement
                if (
                    isinstance(
                        action, (ValidationFailureAction, FunctionCallNotExistsAction)
                    )
                    and metadata is not None
                ):
                    replacement = MCPAction(name=metadata.function_name, arguments={})
                    replacement.tool_call_metadata = metadata
                    replacement.response_id = action.response_id
                    action = replacement
                action = trace_safe_action(action)
                append(action, EventSource.AGENT)
                if metadata is None:
                    failure = "explicit_finish_required"
                    break
                if isinstance(action, VisionRejectedToolAction):
                    rejected_generations += 1
                    observation = ErrorObservation(content=action.rejection)
                    observation.tool_call_metadata = metadata
                    append(observation, EventSource.ENVIRONMENT)
                    continue
                name = metadata.function_name
                sampled = next(
                    (
                        c
                        for c in (
                            metadata.model_response.choices[0].message.tool_calls or []
                        )
                        if c.id == metadata.tool_call_id
                    ),
                    None,
                )
                if sampled is None:
                    failure = "explicit_finish_required"
                    break
                tool_counts[name] = tool_counts.get(name, 0) + 1
                try:
                    arguments = json.loads(sampled.function.arguments)
                    repeated.record(name, sampled.function.arguments)
                    tool_started = time.monotonic()
                    result = await gateway.call(
                        f"call_{gateway.state['actions']:04d}_{client.calls}",
                        name,
                        arguments,
                    )
                    client.observe_tool_result(name, result)
                    tool_seconds[name] = (
                        tool_seconds.get(name, 0.0) + time.monotonic() - tool_started
                    )
                    if config.efficiency.enabled:
                        if result.get("code_changed"):
                            gateway.state["readonly_streak"] = 0
                            gateway.state["last_mutation_model_call"] = client.calls
                        else:
                            gateway.state["readonly_streak"] = (
                                gateway.state.get("readonly_streak", 0) + 1
                            )
                        progress: dict[str, Any] = dict(
                            calls_remaining=config.max_tool_calls
                            - gateway.state["actions"],
                            model_calls_remaining=config.max_model_calls - client.calls,
                            output_tokens_remaining=config.max_output_tokens
                            - client.output_tokens,
                            current_revision=gateway.state["revision"],
                            renders_remaining=max(
                                0, config.max_renders - gateway.state["render_count"]
                            ),
                            repeated_identical_calls=repeated.consecutive,
                            valid_current_render=gateway.complete_render(
                                gateway.state.get("last_render")
                            ),
                        )
                        if config.wall_seconds is not None:
                            progress["seconds_remaining"] = round(
                                config.wall_seconds - (time.monotonic() - started)
                            )
                        result = {**result, "episode_progress": progress}
                    visible = result.get("visible_images", [])
                    feedback = result
                    if (
                        config.efficiency.enabled
                        and config.efficiency.compact_tool_feedback
                    ):
                        feedback_started = time.monotonic()
                        try:
                            feedback = await gateway.actor_feedback(
                                name,
                                result,
                                config.efficiency.feedback_diagnostic_limit,
                            )
                        finally:
                            feedback_seconds += time.monotonic() - feedback_started
                    feedback = gateway.model_feedback(feedback)
                    if visible:
                        observation = VisionImageObservation(
                            content=json.dumps(feedback),
                            code=name,
                            image_urls=[
                                image_url(
                                    harness.store, Blob.model_validate(i["blob"])
                                )
                                for i in visible
                            ],
                        )
                    else:
                        observation = MCPObservation(
                            content=json.dumps(feedback), name=name
                        )
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    observation = ErrorObservation(content=str(exc))
                observation.tool_call_metadata = metadata
                append(observation, EventSource.ENVIRONMENT)
                if gateway.state.get("submitted_ref"):
                    submission_mode = "agent_finish"
                    break
            if not gateway.state.get("submitted_ref"):
                failure = failure or "tool_budget_exhausted"
    except (EpisodeLimit, TimeoutError) as exc:
        failure = str(exc) or "wall_timeout"
    result = dict(
        sample_id=task.id,
        harness=agent.VERSION,
        agent="CodexAgent",
        submitted_ref=gateway.state.get("submitted_ref"),
        last_render=gateway.state.get("last_render"),
        last_execute=gateway.state.get("last_execute"),
        failure=failure,
        model_calls=client.calls,
        output_tokens=client.output_tokens,
        tool_counts=tool_counts,
        elapsed_seconds=time.monotonic() - started,
        task_ref=task_ref.model_dump(),
        store=str(harness.store.root),
        workspace=str(root),
        submission_mode=submission_mode,
        rejected_generations=rejected_generations,
        prose_corrections=prose_corrections,
        timings=dict(
            model_seconds=client.model_seconds,
            completion_trace_seconds=client.trace_seconds,
            tool_seconds=tool_seconds,
            feedback_seconds=feedback_seconds,
        ),
        repeated_tool_calls=dict(
            maximum_consecutive=repeated.maximum_consecutive,
            penalized_calls=repeated.penalized_calls,
        ),
    )
    (root / "episode.json").write_text(json.dumps(result, indent=2))
    return result
