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

"""Bind temporal captions to the actual initial reference image bytes."""

import base64
import hashlib
from typing import Any

from vision2code.core.types import Task


def label_video_frames(messages: list[dict[str, Any]], task: Task) -> list[dict[str, Any]]:
    """Interleave actual observation times without changing images or history.

    Called before context budgeting for scoring-frame initial attachments only.
    Validate image identities instead of guessing their order from a filename.
    """
    if task.input_modality != "video":
        return messages
    initial_index = next((i for i, m in enumerate(messages) if m["role"] == "user"), None)
    if initial_index is None:
        raise ValueError("Video frame labels require the initial user message")
    initial = messages[initial_index]
    parts = initial["content"]
    if not isinstance(parts, list):
        raise ValueError("Video frame labels require multimodal input parts")
    attached = [part for part in parts if part["type"] == "image_url"]
    if len(attached) != len(task.images):
        raise ValueError("Initial video image count differs from the task")
    observations = {observation.id: observation for observation in task.observations}
    captions = []
    for part, frame in zip(attached, task.images, strict=True):
        url = part["image_url"]["url"]
        if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
            raise ValueError("Video frame labels require inline image data")
        pixels = base64.b64decode(url.split(",", 1)[1], validate=True)
        if hashlib.sha256(pixels).hexdigest() != frame.blob.sha256:
            raise ValueError("Initial video image identity differs from the task")
        if frame.role != "target":
            captions.append(None)
            continue
        if frame.observation_id not in observations:
            raise ValueError("Reference video frame has no declared observation time")
        observation = observations[frame.observation_id]
        captions.append({"type": "text", "text": (
            f"REFERENCE FRAME {observation.id}: actual time {observation.time_seconds} seconds "
            "from clip start. The following image is the target at this time."
        )})
    labeled = []
    frame_index = 0
    for part in parts:
        if part["type"] == "image_url":
            caption = captions[frame_index]
            if caption is not None and (not labeled or labeled[-1] != caption):
                labeled.append(caption)
            frame_index += 1
        labeled.append(part)
    result = list(messages)
    result[initial_index] = {**initial, "content": labeled}
    return result
