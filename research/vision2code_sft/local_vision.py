# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Send small SFT row references; materialize exact native pixels once per node."""

import fcntl
import hashlib
import io
import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch

from nemo_rl.data.multimodal_utils import PackedTensor


def reference_datum(
    saved: dict[str, Any], index: int, multiplier: float
) -> dict[str, Any]:
    """Keep token/grid tensors intact and replace only the pixel transport."""
    entry = dict(
        role="assistant",
        content="",
        token_ids=saved["input_ids"],
        token_loss_mask=saved["token_loss_mask"],
        pixel_values=PackedTensor(torch.tensor([[index]], dtype=torch.int64), 0),
        image_grid_thw=PackedTensor(saved["image_grid_thw"], 0),
    )
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in saved:
            # Match extract_multimodal_model_inputs: token-aligned maps are
            # one-dimensional inside a message, before batch padding.
            entry[key] = saved[key].reshape(-1)
    return dict(
        message_log=[entry],
        length=len(saved["input_ids"]),
        loss_multiplier=multiplier,
        idx=index,
        extra_env_info=None,
        task_name="vision2code_" + saved["source_task"],
    )


class NodeVisionCache:
    """Node-local mmap cache with one producer and two global batches retained."""

    def __init__(self, manifest: Path, cache: Path, expected_sha256: str) -> None:
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("Worker vision manifest differs from the driver")
        self.manifest = json.loads(raw)
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.processor: Any = None

    def _pixels(self, index: int) -> torch.Tensor:
        if not 0 <= index < len(self.manifest["order"]):
            raise ValueError("Invalid SFT pixel reference")
        record = self.manifest["rows"][self.manifest["order"][index]]
        batch = self.cache / f"batch_{index // self.manifest['batch_size']:06d}"
        batch.mkdir(exist_ok=True)
        target = batch / (record["sha256"] + ".pt")
        with target.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.exists():
                raw = Path(record["file"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                    raise ValueError("Encoded SFT record changed")
                # Heavy image processing happens in one producer per node.
                from codec import datum, processor

                saved = torch.load(
                    io.BytesIO(raw), weights_only=True, map_location="cpu"
                )
                if self.processor is None:
                    self.processor = processor()
                entry = datum(saved, self.processor, index)["message_log"][0]
                pixels = entry["pixel_values"].as_tensor()
                if (
                    hashlib.sha256(pixels.contiguous().numpy().tobytes()).hexdigest()
                    != saved["pixel_values_sha256"]
                ):
                    raise ValueError(
                        "Node-local pixels differ from sealed native pixels"
                    )
                pending = target.with_suffix(f".{os.getpid()}.pending")
                try:
                    torch.save(
                        dict(pixels=pixels, record_sha256=record["sha256"]), pending
                    )
                    pending.replace(target)
                finally:
                    pending.unlink(missing_ok=True)
            result = torch.load(
                target, mmap=True, weights_only=True, map_location="cpu"
            )
            if result["record_sha256"] != record["sha256"]:
                raise ValueError("Node-local pixel cache identity changed")
            return result["pixels"]

    def materialize(self, data: Any) -> None:
        """Replace physical reference segments, preserving all row mappings."""
        packed = data["pixel_values"]
        if not isinstance(packed, PackedTensor) or packed.dim_to_pack != 0:
            raise ValueError("Expected packed SFT pixel references")
        references = packed.tensors
        if any(
            t is None or t.dtype != torch.int64 or t.shape != (1, 1) for t in references
        ):
            raise ValueError("Pixel references must each hold one dataset index")
        indices = [int(t.item()) for t in references]
        batches = {i // self.manifest["batch_size"] for i in indices}
        if len(batches) != 1:
            raise ValueError("Pixel references cross global SFT batch boundaries")
        batch = batches.pop()
        with (self.cache / "prune.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for directory in self.cache.glob("batch_*"):
                if int(directory.name.removeprefix("batch_")) < batch - 1:
                    shutil.rmtree(directory)
        # PackedTensor's row offsets and provenance still describe the same
        # physical segments. Only their representation changes on this worker.
        packed.tensors = [self._pixels(index) for index in indices]
