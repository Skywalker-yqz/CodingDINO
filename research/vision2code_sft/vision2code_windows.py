# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Normalize and validate multimodal multi-turn SFT trajectory windows."""

import base64
import hashlib
import json
import re


def clean_content(value, images):
    if isinstance(value, str) or value is None:
        return value or ""
    result = []
    for block in value:
        if block["type"] == "text":
            result.append({"type": "text", "text": block["text"]})
        elif block["type"] == "image_url":
            url = block["image_url"]["url"]
            header, payload = url.split(",", 1)
            if header not in ("data:image/png;base64", "data:image/jpeg;base64"):
                raise ValueError(f"Unsupported image source: {header[:80]}")
            raw = base64.b64decode(payload, validate=True)
            digest = hashlib.sha256(raw).hexdigest()
            suffix = ".png" if "png" in header else ".jpg"
            path = images / (digest + suffix)
            try:
                with path.open("xb") as f:
                    f.write(raw)
            except FileExistsError:
                if path.read_bytes() != raw:
                    raise ValueError(f"Image digest collision: {path}")
            result.append({"type": "image", "image": str(path)})
        else:
            raise ValueError(f"Unsupported content block: {block['type']}")
    return result


def clean_message(message, images, *, allow_invalid_arguments=False):
    role = message["role"]
    if role not in ("system", "user", "assistant", "tool"):
        raise ValueError(f"Unexpected role {role}")
    content = clean_content(message.get("content"), images)
    if role == "assistant":
        if isinstance(content, list):
            if any(b["type"] != "text" for b in content):
                raise ValueError("Assistant output images are not supported")
            content = "".join(b["text"] for b in content)
        content = re.sub(r"^\s*<think>.*?</think>\s*", "", content, flags=re.S)
        if "<think>" in content or "</think>" in content:
            raise ValueError("Unbalanced or embedded assistant thinking")
    result = {"role": role, "content": content}
    if role == "assistant":
        result["reasoning_content"] = ""
    for key in ("tool_call_id", "name"):
        if key in message:
            result[key] = message[key]
    if message.get("tool_calls"):
        calls = []
        for call in message["tool_calls"]:
            function = call["function"]
            arguments = function["arguments"]
            raw_arguments = arguments
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    if not allow_invalid_arguments:
                        raise
            if not isinstance(arguments, dict):
                if not allow_invalid_arguments or not isinstance(raw_arguments, str):
                    raise ValueError("Tool arguments must be JSON objects")
                arguments = raw_arguments
            calls.append(
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": function["name"], "arguments": arguments},
                }
            )
        result["tool_calls"] = calls
    return result


def image_content(content, episode, images, checked):
    if not isinstance(content, list):
        return content or ""
    blocks = []
    for block in content:
        if block["type"] == "text":
            blocks.append({"type": "text", "text": block["text"]})
            continue
        if block["type"] != "image_url":
            raise ValueError(f'Unsupported input block: {block["type"]}')
        url = block["image_url"]["url"]
        if not isinstance(url, dict) or set(url) != {"$image"}:
            blocks.extend(
                clean_message({"role": "user", "content": [block]}, images)["content"]
            )
            continue
        ref = url["$image"]
        source = (episode / ref["path"]).resolve()
        if not source.is_relative_to(episode.resolve()):
            raise ValueError("Image escaped its episode")
        suffix = {"image/png": ".png", "image/jpeg": ".jpg"}[ref["media_type"]]
        destination = images / (ref["sha256"] + suffix)
        key = (str(source), ref["sha256"])
        if key not in checked:
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
                raise ValueError("Image digest mismatch")
            try:
                with destination.open("xb") as stream:
                    stream.write(raw)
            except FileExistsError:
                if destination.read_bytes() != raw:
                    raise ValueError("Export image collision")
            checked.add(key)
        blocks.append({"type": "image", "image": str(destination.resolve())})
    return blocks


def normalize(message, episode, images, checked):
    if isinstance(message.get("content"), list):
        cleaned = clean_message(
            {**message, "content": ""}, images, allow_invalid_arguments=True
        )
        cleaned["content"] = image_content(
            message["content"], episode, images, checked
        )
        return cleaned
    return clean_message(message, images, allow_invalid_arguments=True)


def validate_pairs(messages):
    pending = set()
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            if pending:
                raise ValueError("Previous assistant call is missing tool observations")
            calls = [c["id"] for c in message.get("tool_calls", [])]
            if len(calls) != len(set(calls)):
                raise ValueError("Duplicate tool call IDs in one turn")
            pending.update(calls)
        elif message["role"] == "tool":
            ident = message["tool_call_id"]
            if ident not in pending:
                raise ValueError("Orphan or duplicate tool observation")
            pending.remove(ident)
        if index == len(messages) - 2 and pending:
            raise ValueError("Context ends with unanswered tool calls")
    if messages[-1]["role"] != "assistant":
        raise ValueError("Window must end with the real model response")
