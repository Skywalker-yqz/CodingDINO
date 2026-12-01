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
"""Exclude formatter-added closing tags after a genuinely truncated tool call."""

import hashlib
import io
from pathlib import Path

from fulltrace_encode import write

POLICY = "exclude_added_partial_tool_closures_v1"


def exclusions(saved, record, tokenizer, mode):
    from all_llm_supervision import build_mask

    assistants = [m for m in record["messages"] if m["role"] == "assistant"]
    ids = saved["input_ids"].tolist()
    _, audits = build_mask(ids, tokenizer, assistants, mode)
    spans = []
    for message, audit in zip(assistants, audits, strict=True):
        calls = message.get("tool_calls") or []
        if (
            message.get("sft_response_finish_reason") != "length"
            or not calls
            or not isinstance(calls[-1]["function"]["arguments"], str)
        ):
            continue
        end = audit["target_end"] - 1
        start = None
        # The shipped template can render literal backslash-n separators, and
        # BPE can merge punctuation at either edge of a closing tag. Bind the
        # actual decoded suffix to whole token coordinates instead of assuming
        # standalone-token encoding has the same segmentation.
        for position in range(end - 1, max(audit["target_start"] - 1, end - 64), -1):
            suffix = tokenizer.decode(ids[position:end], skip_special_tokens=False)
            if "</function>" not in suffix:
                continue
            tail = suffix[suffix.rfind("</function>") + len("</function>") :]
            if (
                not tail.endswith("</tool_call>")
                or tail[: -len("</tool_call>")].replace("\\n", "\n").strip()
            ):
                raise ValueError("Unqualified native partial-call closing sequence")
            start = position
            break
        if start is None:
            raise ValueError(
                "Cannot bind the formatter-added partial-call footer to native token coordinates"
            )
        spans.append([start, end])
    return spans


def attach(metadata, record, output, mode, tokenizer):
    import torch

    if not any(
        m.get("sft_response_finish_reason") == "length"
        and any(
            isinstance(c["function"]["arguments"], str) for c in m.get("tool_calls", [])
        )
        for m in record["messages"]
        if m["role"] == "assistant"
    ):
        return metadata
    raw = Path(metadata["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
        raise ValueError(
            "Original tensor changed before applying the native partial-output correction"
        )
    saved = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    spans = exclusions(saved, record, tokenizer, mode)
    mask = saved["token_loss_mask"].clone()
    for start, end in spans:
        mask[start:end] = 0
    path = output / mode / "partial_tool_overlays" / (metadata["id"] + ".json")
    value = dict(
        policy=POLICY,
        id=metadata["id"],
        base_tensor_sha256=metadata["sha256"],
        zero_spans=spans,
        base_supervised_tokens=metadata["supervised_tokens"],
        supervised_tokens=int(mask.sum()),
        input_ids_unchanged=True,
        pixels_unchanged=True,
    )
    write(path, value)
    return dict(
        metadata,
        base_supervised_tokens=metadata["supervised_tokens"],
        supervised_tokens=int(mask.sum()),
        partial_tool_overlay=str(path),
        partial_tool_overlay_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
