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
"""Recognize vLLM's context rejection without treating other HTTP errors as limits."""

import re
from typing import Any


class ServerContextLimit(RuntimeError):
    """A server-measured prompt and the context length of that same service."""

    def __init__(self, prompt_tokens: int, context_tokens: int, *, exact: bool = True) -> None:
        self.prompt_tokens = prompt_tokens
        self.context_tokens = context_tokens
        self.exact = exact
        super().__init__(f"Server prompt {'=' if exact else '>='}{prompt_tokens}, context={context_tokens}")


def parse_context_rejection(body: Any) -> ServerContextLimit | None:
    """Parse the pinned vLLM validation format; a truncated count is a lower bound."""
    if not isinstance(body, dict) or not isinstance(body.get("error"), dict):
        return None
    message = body["error"].get("message", "")
    if not isinstance(message, str):
        return None
    direct = re.search(r"Input length \((\d+)\) exceeds model's maximum context length \((\d+)\)", message)
    if direct is not None:
        return ServerContextLimit(int(direct[1]), int(direct[2]))
    maximum = re.search(r"maximum context length is (\d+) tokens", message)
    prompt = re.search(r"prompt contains (at least )?(\d+) input tokens", message)
    if maximum is None:
        return None
    if prompt is None:
        # The renderer may reject a character bound before tokenization. It is
        # recognizable, but needs /tokenize before any stop or output adjustment.
        if "your prompt contains" in message and "characters" in message:
            return ServerContextLimit(0, int(maximum[1]), exact=False)
        return None
    return ServerContextLimit(int(prompt[2]), int(maximum[1]), exact=prompt[1] is None)
