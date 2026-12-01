# SPDX-License-Identifier: Apache-2.0
"""Native sampling receipts and Chat/Responses conversion shared by task adapters."""

import copy
import json
import math
from nemo_gym.openai_utils import NeMoGymChatCompletionCreateParamsNonStreaming
from nemo_gym.responses_converter import VLLMConverter
from vision2code_agentic_rl.gym.tokens import is_gym_context_overflow


def chat_request(
    parameters: dict, *, prefix_token_ids: list[int] | None = None
) -> dict:
    """Carry vLLM extensions through Gym's validated metadata transport."""
    body = copy.deepcopy(parameters)
    metadata = body.setdefault("metadata", {})
    if "chat_template_kwargs" in body:
        metadata["chat_template_kwargs"] = json.dumps(body.pop("chat_template_kwargs"))
    extra = json.loads(metadata.get("extra_body", "{}"))
    if "thinking_token_budget" in body:
        extra["thinking_token_budget"] = body.pop("thinking_token_budget")
    if prefix_token_ids is not None:
        # Use the engine's existing prefix splice. Re-rendering a budget-forced
        # </think> or a truncated tool call can change whitespace/tokenization.
        extra["required_prefix_token_ids"] = list(prefix_token_ids)
    if extra:
        metadata["extra_body"] = json.dumps(extra)
    return NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
        body
    ).model_dump(exclude_unset=True)


def checked_response_prefix(previous: list[int], response: dict) -> list[int]:
    """Reject changed history or incomplete sampling receipts at the RPC boundary."""
    # Gym's explicit context rejection contains no sampled tokens. Let the
    # harness persist this receipt and finish on its existing budget path.
    if is_gym_context_overflow(response):
        return list(previous)
    message = response["choices"][0]["message"]
    prompt = message.get("prompt_token_ids")
    generated = message.get("generation_token_ids")
    logprobs = message.get("generation_log_probs")
    if prompt is None or generated is None or logprobs is None:
        raise ValueError("Video model omitted native token IDs/logprobs")
    if prompt[: len(previous)] != previous:
        raise ValueError("Video model changed the sampled token prefix")
    if len(generated) != len(logprobs) or not all(
        math.isfinite(value) and value <= 1e-5 for value in logprobs
    ):
        raise ValueError("Video model returned invalid native logprobs")
    return prompt + generated


def trajectory_items(messages: list[dict]):
    """Adapt Chat content parts before using Gym's Responses converter."""
    messages = copy.deepcopy(messages)
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        if message["role"] in {"user", "system", "developer"}:
            parts = []
            for part in content:
                if part["type"] == "text":
                    parts.append({"type": "input_text", "text": part["text"]})
                elif part["type"] == "image_url":
                    parts.append(
                        {
                            "type": "input_image",
                            "image_url": part["image_url"]["url"],
                            "detail": part["image_url"].get("detail", "auto"),
                        }
                    )
                else:
                    raise ValueError(f"Unsupported Chat content: {part['type']}")
            message["content"] = parts
        elif message["role"] == "assistant":
            message["content"] = "\n".join(part["text"] for part in content)
    return VLLMConverter(
        return_token_id_information=False
    ).chat_completions_messages_to_responses_items(messages)
