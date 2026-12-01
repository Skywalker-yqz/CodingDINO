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
"""Bound model-visible reference frames after timestamp identity validation."""

import base64
import hashlib
import io
from typing import Any

from PIL import Image


class VideoInputs:
    def __init__(self, max_edge: int) -> None:
        self.max_edge = max_edge
        self.cache: dict[str, str] = {}
        self.records: dict[str, dict[str, Any]] = {}

    def image(self, url: str) -> str:
        key = hashlib.sha256(url.encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if not url.startswith('data:image/') or ';base64,' not in url:
            raise ValueError('Video inputs require inline image data')
        raw = base64.b64decode(url.split(',', 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as source:
            before = list(source.size)
            if max(source.size) > self.max_edge:
                resized = source.convert('RGB')
                resized.thumbnail((self.max_edge, self.max_edge), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                resized.save(buffer, format='PNG')
                output = buffer.getvalue()
                result = 'data:image/png;base64,' + base64.b64encode(output).decode()
                after = list(resized.size)
            else:
                output, result, after = raw, url, before
        self.cache[key] = result
        self.records[key] = dict(source_sha256=hashlib.sha256(raw).hexdigest(),
                                 source_size=before, input_sha256=hashlib.sha256(output).hexdigest(),
                                 input_size=after, max_edge=self.max_edge)
        return result

    def messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        initial = next((i for i, m in enumerate(messages) if m['role'] == 'user'), None)
        result = []
        for index, message in enumerate(messages):
            content = message.get('content')
            inspect = isinstance(content, list) and any(
                p.get('type') == 'text' and 'Image observation from view_image,' in p.get('text', '')
                for p in content)
            if isinstance(content, list) and (index == initial or inspect):
                parts = [{**p, 'image_url': {**p['image_url'], 'url': self.image(p['image_url']['url'])}}
                         if p.get('type') == 'image_url' else p for p in content]
                result.append({**message, 'content': parts})
            else:
                result.append(message)
        return result
