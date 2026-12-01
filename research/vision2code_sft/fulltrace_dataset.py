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
"""Read immutable complete-trajectory tensors using their explicit loss masks."""

import hashlib
import io
import json
from pathlib import Path

from codec import datum, processor
from fulltrace_encode import POLICY


class FullTraceDataset:
    def __init__(self, manifest, *, defer_vision=False):
        self.path = Path(manifest)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.manifest = json.loads(raw)
        self.task_data_processors = {}
        self._processor = None
        self.defer_vision = defer_vision
        self.observed_indices = []
        m = self.manifest
        if (
            not m["complete"]
            or m["supervision_revision"] != POLICY
            or set(m["order"]) != set(m["rows"])
            or m["batch_size"] != 64
            or len(m["order"]) != m["real_presentations"] + m["padding"]
        ):
            raise ValueError("A sealed full native trajectory corpus is required")

    def __len__(self):
        return len(self.manifest["order"])

    def __getitem__(self, index):
        import torch

        ident = self.manifest["order"][index]
        meta = self.manifest["rows"][ident]
        raw = Path(meta["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError("Frozen tensor changed: " + ident)
        saved = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        if (
            saved["statistics"]["supervision_revision"] != POLICY
            or int(saved["token_loss_mask"].sum())
            != meta.get("base_supervised_tokens", meta["supervised_tokens"])
            or len(saved["input_ids"]) != meta["sequence_tokens"]
        ):
            raise ValueError("Native target mask or denominator changed")
        if meta.get("partial_tool_overlay"):
            from fulltrace_mask_overlay import POLICY as OVERLAY_POLICY

            overlay_raw = Path(meta["partial_tool_overlay"]).read_bytes()
            if (
                hashlib.sha256(overlay_raw).hexdigest()
                != meta["partial_tool_overlay_sha256"]
            ):
                raise ValueError("Frozen partial-tool mask correction changed")
            overlay = json.loads(overlay_raw)
            if (
                overlay["base_tensor_sha256"] != meta["sha256"]
                or overlay["policy"] != OVERLAY_POLICY
            ):
                raise ValueError(
                    "Partial-tool correction belongs to a different source tensor"
                )
            mask = saved["token_loss_mask"].clone()
            for start, end in overlay["zero_spans"]:
                mask[start:end] = 0
            if int(mask.sum()) != meta["supervised_tokens"]:
                raise ValueError("Corrected generated-token loss denominator changed")
            saved = dict(saved, token_loss_mask=mask)
        multiplier = float(index < self.manifest["real_presentations"])
        if multiplier:
            self.observed_indices.append(index)
        if self.defer_vision:
            from local_vision import reference_datum

            return reference_datum(saved, index, multiplier)
        if self._processor is None:
            self._processor = processor()
        return datum(saved, self._processor, index, multiplier)
