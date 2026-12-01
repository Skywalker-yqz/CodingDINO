"""Routing hints only; vLLM remains the authority on exact KV cache validity."""

import hashlib
import json
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class SchedulerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_concurrency: int = Field(default=64, gt=0)
    per_replica: int = Field(default=2, gt=0)
    episodes_per_replica: int = Field(default=2, gt=0)
    mode: Literal["fixed", "dynamic", "hash", "soft_affinity"] = "fixed"
    affinity_load_slack: int = Field(default=1, ge=0)
    affinity_credit: float = Field(default=1.25, ge=0, le=2)
    hint_ttl_seconds: float = Field(default=1800, gt=0)
    hint_capacity: int = Field(default=2048, gt=0)


def request_hints(body):
    # Do not count megabytes of base64 as text tokens. The estimate is a
    # scheduling heuristic, never an assertion about actual model positions.
    def compact(value):
        if isinstance(value, str) and value.startswith("data:image/"):
            return {
                "image_sha256": hashlib.sha256(value.encode()).hexdigest(),
                "estimated_image_tokens": 1024,
            }
        if isinstance(value, list):
            return [compact(x) for x in value]
        if isinstance(value, dict):
            return {k: compact(v) for k, v in value.items()}
        return value

    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()

    signature = {
        k: body[k]
        for k in ("model", "tools", "chat_template_kwargs", "mm_processor_kwargs")
        if k in body
    }
    if "extra_body" in body:
        signature["extra_body"] = {
            k: v for k, v in body["extra_body"].items() if k not in ("seed", "reasoning_effort")
        }
    chain = hashlib.sha256(encode(compact(signature))).digest()
    result = []
    tokens = 0
    items = body.get("messages", body.get("prompt", []))
    if not isinstance(items, list):
        items = [items]
    for item in items:
        value = compact(item)
        raw = encode(value)
        image_count = raw.count(b'"estimated_image_tokens":1024')
        tokens += max(1, len(raw) // 4) + 1024 * image_count
        chain = hashlib.sha256(chain + raw).digest()
        result.append({"hash": chain.hex(), "tokens": tokens})
    return result, max(1, tokens)
