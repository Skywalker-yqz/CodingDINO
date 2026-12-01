"""OpenAI-compatible Chat transport with streaming and immutable attempt records."""

import asyncio
import base64
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import httpx
from PIL import Image

from img2blender.config import ModelConfig
from img2blender.errors import InfrastructureError, ProtocolError
from img2blender.harness.tools import from_message
from img2blender.harness.types import ModelTurn
from img2blender.storage import digest, read_json, write_json


def wire_messages(messages):
    result = []
    for message in messages:
        row = dict(message)
        if isinstance(row["content"], list):
            parts = []
            for part in row["content"]:
                if part["type"] == "image":
                    path = Path(part["path"])
                    with Image.open(path) as im:
                        mime = Image.MIME[im.format]
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime};base64,"
                                + base64.b64encode(path.read_bytes()).decode()
                            },
                        }
                    )
                else:
                    parts.append(part)
            row["content"] = parts
        result.append(row)
    return result


async def _error_response(response, key):
    """Keep bounded server diagnostics without recording credentials or cookies."""
    limit = 8192
    content = bytearray()
    details = {}
    try:
        async for chunk in response.aiter_bytes():
            content.extend(chunk[: limit - len(content)])
            if len(content) == limit:
                details["body_limit_reached"] = True
                break
    except httpx.HTTPError as exc:
        details["body_read_error"] = str(exc).replace(key, "[REDACTED]")
    body = bytes(content).decode("utf-8", errors="replace").replace(key, "[REDACTED]")
    if details.get("body_limit_reached") or details.get("body_read_error"):
        # A bounded or interrupted body may end midway through the credential.
        for length in range(min(len(key), len(body)), 0, -1):
            if body.endswith(key[:length]):
                body = body[:-length] + "[REDACTED]"
                break
    details["body"] = body
    details["request_ids"] = {
        name: response.headers[name].replace(key, "[REDACTED]")[:512]
        for name in ("x-request-id", "x-dashscope-request-id", "request-id")
        if name in response.headers
    }
    return details


class ChatClient:
    def __init__(self, config: ModelConfig):
        self.config = config

    def _key(self):
        if self.config.key_file is not None:
            return self.config.key_file.read_text().strip()
        return os.environ[self.config.key_env]

    async def complete(self, messages, output: Path, tools=None) -> dict:
        output.mkdir(parents=True, exist_ok=True)
        body = {
            "model": self.config.model,
            "messages": wire_messages(messages),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "reasoning_effort": self.config.reasoning_effort,
            "enable_thinking": True,
            "preserve_thinking": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            if self.config.wire_format == "tools":
                body.update(tools=tools, tool_choice="auto")
            else:
                body["messages"] = [dict(row) for row in body["messages"]]
                body["messages"][0]["content"] += (
                    "\nReturn one JSON object {name, arguments}. Tool schemas:\n"
                    + json.dumps(tools)
                )
                body["response_format"] = {"type": "json_object"}
        fingerprint = digest(body)
        if (output / "request.json").exists():
            if read_json(output / "request.json")["fingerprint"] != fingerprint:
                raise InfrastructureError(
                    "Saved request identity differs; refusing stale response reuse"
                )
        else:
            write_json(
                output / "request.json",
                {
                    "fingerprint": fingerprint,
                    "messages": messages,
                    "model": self.config.model,
                    "max_tokens": self.config.max_tokens,
                    "reasoning_effort": self.config.reasoning_effort,
                    "tools": tools,
                },
            )
        if (output / "response.json").exists():
            return read_json(output / "response.json")
        first_attempt = len(list(output.glob("attempt_*")))
        key = self._key()
        for retry in range(self.config.retries):
            directory = output / f"attempt_{first_attempt + retry:03d}"
            directory.mkdir(exist_ok=False)
            write_json(
                directory / "request.json", {"fingerprint": fingerprint, "started": time.time()}
            )
            start = time.monotonic()
            provider_error = None
            try:
                message = {"role": "assistant", "content": "", "reasoning_content": ""}
                calls, usage, finish, response_id = {}, None, None, None
                async with httpx.AsyncClient(
                    timeout=self.config.timeout_seconds, trust_env=False
                ) as client:
                    async with client.stream(
                        "POST",
                        self.config.endpoint,
                        json=body,
                        headers={"Authorization": "Bearer " + key},
                    ) as response:
                        if response.is_error:
                            provider_error = await _error_response(response, key)
                        response.raise_for_status()
                        with (directory / "events.jsonl").open("x") as events:
                            async for line in response.aiter_lines():
                                if not line.startswith("data:"):
                                    continue
                                data = line[5:].strip()
                                if data == "[DONE]":
                                    break
                                event = json.loads(data)
                                events.write(json.dumps(event, ensure_ascii=False) + "\n")
                                events.flush()
                                response_id = event.get("id", response_id)
                                if event.get("usage"):
                                    usage = event["usage"]
                                for choice in event.get("choices", []):
                                    if choice.get("index", 0) != 0:
                                        continue
                                    delta = choice.get("delta", {})
                                    for field in ("content", "reasoning_content"):
                                        message[field] += delta.get(field) or ""
                                    for call in delta.get("tool_calls") or []:
                                        entry = calls.setdefault(
                                            call["index"],
                                            {
                                                "id": "",
                                                "type": "function",
                                                "function": {"name": "", "arguments": ""},
                                            },
                                        )
                                        if call.get("id"):
                                            entry["id"] = call["id"]
                                        for field in ("name", "arguments"):
                                            entry["function"][field] += (
                                                call.get("function", {}).get(field) or ""
                                            )
                                    finish = choice.get("finish_reason") or finish
                if finish is None:
                    raise httpx.ReadError("Streaming response ended without a finish reason")
                if calls:
                    message["tool_calls"] = [calls[i] for i in sorted(calls)]
                raw = {
                    "id": response_id,
                    "model": self.config.model,
                    "message": message,
                    "usage": usage,
                    "finish_reason": finish,
                    "seconds": time.monotonic() - start,
                }
                write_json(directory / "response.json", raw)
                write_json(output / "response.json", raw)
                return raw
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                status = (
                    exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                )
                write_json(
                    directory / "error.json",
                    {
                        "error": str(exc).replace(key, "[REDACTED]"),
                        "http_status": status,
                        "provider_error": provider_error,
                        "usage": None,
                        "seconds": time.monotonic() - start,
                    },
                )
                if status is not None and status not in (408, 429, 500, 502, 503, 504):
                    raise InfrastructureError(f"Provider HTTP {status}") from exc
                if retry + 1 == self.config.retries:
                    raise InfrastructureError(
                        f"Provider failed after {self.config.retries} attempts"
                    ) from exc
                await asyncio.sleep(min(2**retry, 10))
        raise AssertionError("unreachable")

    async def respond(self, messages, tools, output):
        raw = await self.complete(messages, output, tools)
        try:
            action = from_message(raw["message"])
        except (ValueError, KeyError, TypeError, ProtocolError) as exc:
            action = {"name": "invalid", "arguments": {"error": str(exc)}}
        usage = raw.get("usage")
        if not isinstance(usage, dict) or type(usage.get("completion_tokens")) is not int:
            raise InfrastructureError("Provider returned no measured token usage; saved as unknown")
        turn = ModelTurn(
            raw["message"],
            action,
            {
                "completion_tokens": usage["completion_tokens"],
                "finish_reason": raw["finish_reason"],
                "model": self.config.model,
            },
            raw,
        )
        write_json(output / "turn.json", asdict(turn))
        return turn
