# SPDX-License-Identifier: Apache-2.0
"""Preserve sampled Chat tokens and per-turn images for the native Qwen learner."""

import copy
import math
from collections.abc import Iterable
from pathlib import Path

from vision2code_agentic_rl.gym.completion_store import read_completions


def is_gym_context_overflow(response: dict) -> bool:
    """Recognize the pinned Gym proxy's unsampled HTTP-400 length sentinel.

    VLLMModel._create_empty_chat_completion uses this fixed ID. Its context
    error handler sets finish_reason=length before returning without sampling.
    An ordinary completion with missing token metadata must still fail closed.
    """
    choices = response.get("choices") or []
    if (
        response.get("id") != "chtcmpl-123"
        or response.get("usage") is not None
        or len(choices) != 1
        or choices[0].get("finish_reason") != "length"
    ):
        return False
    message = choices[0].get("message") or {}
    return (
        message.get("role") == "assistant"
        and not message.get("content")
        and not message.get("tool_calls")
        and all(
            message.get(key) is None
            for key in (
                "prompt_token_ids",
                "generation_token_ids",
                "generation_log_probs",
            )
        )
    )


def training_output_from_calls(root: Path) -> tuple[list, dict]:
    """Project actual calls without retokenizing text or replacing OpenHands steps.

    The existing Qwen Gym learner consumes token-bearing Responses items and
    images introduced before each sampled turn. The newer external media
    staging API only supports Omni, so it cannot represent these Qwen grids.
    """
    requests = sorted((root / "completions").glob("*.request.json"))
    responses = sorted((root / "completions").glob("*.response.json"))
    if not requests or len(requests) != len(responses):
        raise ValueError("Training requires every model request and response")

    def records() -> Iterable[tuple[dict, dict]]:
        for (request_path, request), (response_path, response) in zip(
            read_completions(root / "completions", "request"),
            read_completions(root / "completions", "response"),
            strict=True,
        ):
            if request_path.name.removesuffix(
                ".request.json"
            ) != response_path.name.removesuffix(".response.json"):
                raise ValueError("Model request/response identities disagree")
            yield request, response

    return training_output_from_records(records())


def training_output_from_records(
    records: Iterable[tuple[dict, dict]],
) -> tuple[list, dict]:
    """Deliver every sampled call and its new images from append-only receipts."""
    from nemo_gym.responses_converter import VLLMConverter

    converter = VLLMConverter(return_token_id_information=True)
    output, prior_messages, prior_tokens = [], [], []
    generated_count = image_count = unsampled_context_overflows = model_calls = 0
    segment_id = 0
    segment_ids: list[int] = []
    segment_lengths: list[int] = []
    segmented = False
    for request, response in records:
        model_calls += 1
        declared_segment = (request.get("metadata") or {}).get("svg_segment_id")
        segmented |= declared_segment is not None
        next_segment = int(declared_segment) if declared_segment is not None else 0
        if next_segment != segment_id:
            if (segment_id, next_segment) != (0, 1) or not prior_tokens:
                raise ValueError("Invalid training segment transition")
            segment_lengths.append(len(prior_tokens))
            prior_messages, prior_tokens = [], []
            segment_id = next_segment
        if is_gym_context_overflow(response):
            # The rejected request produced no tokens or learner image inputs.
            # Keep its raw files; preserve every preceding sampled turn exactly.
            unsampled_context_overflows += 1
            continue
        if unsampled_context_overflows:
            raise ValueError("Sampled response follows terminal context overflow")
        messages = request["messages"]
        if messages[: len(prior_messages)] != prior_messages:
            raise ValueError("OpenHands changed an earlier request prefix")
        images = []
        for message in messages[len(prior_messages) :]:
            content = message.get("content")
            if message["role"] == "assistant" or not isinstance(content, list):
                continue
            for part in content:
                if part["type"] == "image_url":
                    images.append(
                        {
                            "type": "input_image",
                            "image_url": part["image_url"]["url"],
                            "detail": part["image_url"].get("detail", "auto"),
                        }
                    )
        if images:
            output.extend(
                converter.chat_completions_messages_to_responses_items(
                    [{"role": "user", "content": images}]
                )
            )
            image_count += len(images)
        message = response["choices"][0]["message"]
        prompt = message.get("prompt_token_ids")
        generated = message.get("generation_token_ids")
        logprobs = message.get("generation_log_probs")
        if prompt is None or generated is None or logprobs is None:
            raise ValueError("Model server omitted generation-time token IDs/logprobs")
        if prompt[: len(prior_tokens)] != prior_tokens:
            raise ValueError("Sampled token prefixes are not contiguous")
        if len(generated) != len(logprobs) or not all(
            math.isfinite(x) and x <= 1e-5 for x in logprobs
        ):
            raise ValueError("Invalid sampled generation logprobs")
        items = converter.chat_completions_messages_to_responses_items(
            [copy.deepcopy(message)]
        )
        if sum(
            len(item.model_dump().get("generation_token_ids") or []) for item in items
        ) != len(generated):
            raise ValueError("Responses conversion lost or duplicated sampled tokens")
        output.extend(items)
        segment_ids.extend(
            segment_id
            for item in items
            if item.model_dump().get("generation_token_ids")
        )
        generated_count += len(generated)
        prior_messages = messages
        prior_tokens = prompt + generated
    if not generated_count:
        raise ValueError("Training trajectory contains no sampled tokens")
    return output, {
        "model_calls": model_calls,
        "generated_tokens_delivered": generated_count,
        "images_delivered": image_count,
        "total_sequence_tokens": max([*segment_lengths, len(prior_tokens)]),
        "trajectory_segment_ids": segment_ids if segmented else None,
        "segment_sequence_lengths": [*segment_lengths, len(prior_tokens)],
        "delivery": "native_qwen_gym_chat_tokens",
        "unsampled_context_overflows": unsampled_context_overflows,
    }
