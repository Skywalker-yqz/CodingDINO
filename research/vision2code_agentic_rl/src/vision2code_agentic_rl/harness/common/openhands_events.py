# SPDX-License-Identifier: Apache-2.0
"""OpenHands action/observation adapters for Vision2Code image/video episodes."""

from dataclasses import dataclass

from openhands.core.message import Message
from openhands.events.action.mcp import MCPAction
from openhands.events.observation import IPythonRunCellObservation


class VisionImageObservation(IPythonRunCellObservation):
    """Reuse OpenHands' image-bearing observation serialization without a kernel."""

    observation: str = "svg_image"


@dataclass
class VisionRejectedToolAction(MCPAction):
    """Keep rejected calls in native tool history without executing them."""

    rejection: str = ""


def gym_messages(messages: list[Message]) -> list[dict]:
    """Adapt native image observations to Gym's strict OpenAI Chat schema.

    Chat tool messages accept text only. Keep their call IDs and text, then
    attach image pixels in a user message after the entire tool-result group.
    OpenHands State and ConversationMemory retain the native observations.
    """
    result = []
    images = []
    for message in messages:
        serialized = message.model_dump()
        if serialized["role"] != "tool" and images:
            result.append({"role": "user", "content": images})
            images = []
        if serialized["role"] == "tool":
            name = serialized.pop("name", "tool")
            content = serialized.get("content")
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if part["type"] == "image_url":
                        images.extend(
                            [
                                {
                                    "type": "text",
                                    "text": f"Image observation from {name}, tool_call_id={serialized['tool_call_id']}:",
                                },
                                part,
                            ]
                        )
                    elif part["type"] == "text":
                        text_parts.append(part["text"])
                    else:
                        raise ValueError(
                            f"Unsupported observation content: {part['type']}"
                        )
                serialized["content"] = "\n".join(text_parts)
        result.append(serialized)
    if images:
        result.append({"role": "user", "content": images})
    return result
