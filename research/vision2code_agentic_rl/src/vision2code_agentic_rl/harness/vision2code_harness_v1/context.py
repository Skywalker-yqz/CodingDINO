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

"""Local Qwen chat tokenization with a conservative visual/protocol allowance."""

import copy
import hashlib
import json
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path

from jinja2 import Template, TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from .efficiency import QwenContextBound


@lru_cache(maxsize=4)
def load_context_tokenizer(directory: Path):
    """Read the served model's assets once per actor process, without Transformers."""
    paths = ['tokenizer.json', 'chat_template.jinja', 'preprocessor_config.json']
    raw = {name: (directory / name).read_bytes() for name in paths}
    processor = json.loads(raw['preprocessor_config.json'])
    if (processor.get('patch_size') != 16 or processor.get('merge_size') != 2
            or processor.get('size') != {'longest_edge': 16777216, 'shortest_edge': 65536}):
        raise ValueError('Context tokenizer requires the configured Qwen 32px merged visual grid')
    tokenizer = Tokenizer.from_str(raw['tokenizer.json'].decode())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    if tokenizer.token_to_id('<|image_pad|>') is None:
        raise ValueError('Context tokenizer has no Qwen image placeholder token')
    environment = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent,
                          separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise TemplateError(message)

    environment.filters['tojson'] = tojson
    environment.globals['raise_exception'] = raise_exception
    template = environment.from_string(raw['chat_template.jinja'].decode())
    identity = {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()}
    return tokenizer, template, identity


@dataclass
class QwenTokenizerContextBound:
    """Tokenize actual chat text; retain the old visual bound and framing margin.

    This is still an upper-bound estimate, not a claim of server-exact counting.
    The configured tokenizer/template must match the served model. No request or
    audit history is rewritten by this counter.
    """

    directory: Path
    thinking: bool
    tokenizer: Tokenizer = field(init=False, repr=False)
    template: Template = field(init=False, repr=False)
    identity: dict[str, str] = field(init=False)
    visual: QwenContextBound = field(init=False, repr=False)

    def __post_init__(self):
        self.tokenizer, self.template, self.identity = load_context_tokenizer(self.directory.resolve())
        self.visual = QwenContextBound()

    def count(self, messages, tools):
        normalized = copy.deepcopy(messages)
        visual = 0
        for message in normalized:
            content = message.get('content')
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get('type') == 'image_url':
                        url = part['image_url']['url']
                        if not url.startswith('data:image/'):
                            raise ValueError('Context counting requires the attached image bytes')
                        visual += self.visual.image(url)
                    elif isinstance(part, dict) and part.get('type') not in ('text', 'image_url'):
                        raise ValueError('Unsupported multimodal part in Qwen context counter')
                # Match the serving adapter's OpenAI tool text normalization.
                if message['role'] == 'tool' and all(isinstance(p, str) or p.get('type') == 'text' for p in content):
                    message['content'] = ' '.join(p if isinstance(p, str) else p.get('text', '') for p in content)
            if message['role'] == 'assistant':
                for call in message.get('tool_calls', []):
                    function = call['function']
                    if isinstance(function.get('arguments'), str):
                        function['arguments'] = json.loads(function['arguments'])
                    if not isinstance(function.get('arguments'), dict):
                        raise ValueError('Tool arguments must be a JSON object for context counting')
        text = self.template.render(messages=normalized, tools=tools, add_generation_prompt=True,
                                    enable_thinking=self.thinking, add_vision_id=False)
        text_tokens = len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        # Deliberately retain image placeholder tokens and protocol slack. Server
        # usage is audited separately rather than weakening the 128k hard limit.
        return text_tokens + visual + 128 * (len(messages) + len(tools))
