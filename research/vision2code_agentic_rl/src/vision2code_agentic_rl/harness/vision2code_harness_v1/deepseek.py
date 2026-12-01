# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DeepSeek V4.1 context admission using the served checkpoint's reference codec."""

import copy
import hashlib
import importlib.util
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

from tokenizers import Tokenizer


@lru_cache(maxsize=4)
def load_assets(directory: Path) -> tuple[Tokenizer, ModuleType, int, dict[str, str]]:
    """Load immutable tokenizer/encoder assets without importing Torch."""
    paths = ("tokenizer.json", "encoding/encoding.py", "config.json")
    raw = {name: (directory / name).read_bytes() for name in paths}
    config = json.loads(raw["config.json"])
    vision = config["vision_config"]
    if vision["max_image_tokens"] != 1024 or vision["patch_size"] != 14:
        raise ValueError(
            "Unqualified DeepSeek vision encoding; verify its visual bound first"
        )
    spec = importlib.util.spec_from_file_location(
        "vision2code_ds_codec", directory / "encoding/encoding.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError("Missing DeepSeek reference encoder")
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    tokenizer = Tokenizer.from_str(raw["tokenizer.json"].decode())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    identity = {name: hashlib.sha256(value).hexdigest() for name, value in raw.items()}
    return tokenizer, codec, vision["max_image_tokens"], identity


@dataclass
class DeepSeekContextBound:
    """Tokenize real text/tools plus the maximum vision tokens per attached image.

    This is a conservative admission bound, not server-exact multimodal usage.
    Every actual prompt and completion usage is still audited before tool execution.
    Numeric effort avoids serving-version-dependent named tier aliases.
    """

    directory: Path
    thinking: bool
    effort: int
    tokenizer: Tokenizer = field(init=False, repr=False)
    codec: ModuleType = field(init=False, repr=False)
    max_image_tokens: int = field(init=False)
    identity: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        self.tokenizer, self.codec, self.max_image_tokens, self.identity = load_assets(
            self.directory.resolve()
        )

    def encode(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[list[int], int]:
        """Return reference text IDs and attached image count for protocol probes."""
        normalized = copy.deepcopy(messages)
        if not normalized:
            raise ValueError("Cannot encode an empty conversation")
        for message in normalized:
            if message.get("content") is None:
                message["content"] = ""
        if tools:
            normalized[0]["tools"] = copy.deepcopy(tools)
        text, media = self.codec.encode_messages(
            normalized,
            thinking_mode="thinking" if self.thinking else "chat",
            drop_thinking=False,
            reasoning_effort=self.effort,
            return_multi_modal_data=True,
        )
        return self.tokenizer.encode(text, add_special_tokens=False).ids, len(
            media["images"]
        )

    def count(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
        ids, images = self.encode(messages, tools)
        # Retain the placeholder itself and protocol slack. Never replace
        # real input images or rewrite the sampled trace to satisfy this bound.
        return (
            len(ids)
            + images * self.max_image_tokens
            + 128 * (len(messages) + len(tools))
        )
