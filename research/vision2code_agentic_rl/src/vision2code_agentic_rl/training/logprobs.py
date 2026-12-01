# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Validate real raw logprobs before updates and retain bounded input diagnostics."""

import io
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nemo_rl.data.multimodal_utils import PackedTensor
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from vision2code_agentic_rl.config import LogprobGuardConfig
from vision2code_agentic_rl.harness.common.workspace import atomic_write


class CaptureTooLarge(ValueError):
    """An input diagnostic would exceed its configured size limit."""


class InputCapture:
    """Encode tensors without pickle; BF16 values retain their exact uint16 bits."""

    def __init__(self, limit: int | None) -> None:
        self.limit = limit
        self.bytes_used = 0
        self.arrays: dict[str, np.ndarray] = {}

    def encode(self, value: Any) -> Any:
        if isinstance(value, PackedTensor):
            wire, shapes = value.to_wire()
            return {
                # The native jagged wire carries one flattened row per sample.
                # Capture every row; row_shapes restores segment boundaries.
                "packed_tensor": self.encode(None if wire is None else wire.values()),
                "row_shapes": shapes,
                "dim_to_pack": value.dim_to_pack,
                "preprocess_mode": value.preprocess_mode,
                "preprocess_kwargs": value.preprocess_kwargs,
            }
        if isinstance(value, torch.Tensor):
            self.bytes_used += value.numel() * value.element_size()
            if self.limit is not None and self.bytes_used > self.limit:
                raise CaptureTooLarge("Tensor payload exceeded the input capture cap")
            tensor = value.detach().cpu().contiguous()
            key = f"tensor_{len(self.arrays)}"
            self.arrays[key] = (
                tensor.view(torch.uint16).numpy()
                if tensor.dtype == torch.bfloat16
                else tensor.numpy()
            )
            return {
                "array": key,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
            }
        if isinstance(value, dict):
            return {key: self.encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.encode(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"Unsupported input diagnostic type: {type(value).__name__}")

    def archive(self, metadata: dict) -> bytes:
        assert self.limit is not None
        encoded = json.dumps(self.encode(metadata), allow_nan=False).encode()
        if len(encoded) + self.bytes_used > self.limit:
            raise CaptureTooLarge("Input metadata exceeded the capture cap")
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            allow_pickle=False,
            metadata=np.frombuffer(encoded, dtype=np.uint8),
            **self.arrays,
        )
        payload = buffer.getvalue()
        if len(payload) > self.limit:
            raise CaptureTooLarge("Input archive exceeded the capture cap")
        return payload


class _ArchiveShardWriter(io.RawIOBase):
    """A non-seekable ZIP sink that limits each physical file's size."""

    def __init__(self, directory: Path, limit: int) -> None:
        super().__init__()
        self.directory, self.limit = directory, limit
        self.parts: list[dict] = []
        self.total = self.part_bytes = 0
        self.stream = None
        self.digest = hashlib.sha256()

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def tell(self) -> int:
        return self.total

    def _close_part(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.parts.append(
                {
                    "file": Path(self.stream.name).name,
                    "bytes": self.part_bytes,
                    "sha256": self.digest.hexdigest(),
                }
            )
            self.stream = None

    def write(self, data) -> int:
        if self.closed:
            raise ValueError("Write to closed archive")
        view = memoryview(data).cast("B")
        length = len(view)
        while view:
            if self.stream is None:
                self.stream = (self.directory / f"part_{len(self.parts):05d}.bin").open(
                    "xb"
                )
                self.part_bytes = 0
                self.digest = hashlib.sha256()
            size = min(len(view), self.limit - self.part_bytes)
            chunk, view = view[:size], view[size:]
            self.stream.write(chunk)
            self.digest.update(chunk)
            self.part_bytes += size
            self.total += size
            if self.part_bytes == self.limit:
                self._close_part()
        return length

    def flush(self) -> None:
        if self.stream is not None:
            self.stream.flush()

    def close(self) -> None:
        self._close_part()
        super().close()


def write_input_capture(path: Path, metadata: dict, limit: int) -> dict:
    """Commit a lossless NPZ, streaming oversized captures into bounded shards.

    The limit is per physical file, never a limit on complete diagnostic data.
    Concatenating the manifest's parts in order reconstructs a standard NPZ.
    A temporary directory prevents partial captures from authorizing masking.
    """
    try:
        payload = InputCapture(limit).archive(metadata)
    except CaptureTooLarge:
        pass
    else:
        atomic_write(path, payload)
        return {"format": "npz", "path": path.name, "bytes": len(payload)}

    path.parent.mkdir(parents=True, exist_ok=True)
    directory = path.with_suffix(".parts")
    temporary = Path(tempfile.mkdtemp(prefix=directory.name + ".tmp-", dir=path.parent))
    try:
        capture = InputCapture(None)
        encoded = json.dumps(capture.encode(metadata), allow_nan=False).encode()
        with _ArchiveShardWriter(temporary, limit) as writer:
            np.savez_compressed(
                writer,
                allow_pickle=False,
                metadata=np.frombuffer(encoded, dtype=np.uint8),
                **capture.arrays,
            )
        manifest = {
            "format": "npz-shards-v1",
            "archive_bytes": writer.total,
            "shard_limit_bytes": limit,
            "parts": writer.parts,
        }
        encoded_manifest = (json.dumps(manifest, indent=2) + "\n").encode()
        if len(encoded_manifest) > limit:
            raise CaptureTooLarge("Archive shard manifest exceeds per-file limit")
        atomic_write(temporary / "manifest.json", encoded_manifest)
        os.rename(temporary, directory)
        return {
            "format": "npz-shards-v1",
            "path": directory.name,
            "bytes": writer.total + len(encoded_manifest),
            "parts": len(writer.parts),
        }
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


class LogprobGuard:
    """Abort a corrupt whole batch, retaining the original masks and one trajectory."""

    def __init__(
        self, directory: Path, config: LogprobGuardConfig, tokenizer: Any
    ) -> None:
        self.directory = directory
        self.config = config
        self.tokenizer = tokenizer

    def __call__(
        self,
        data: BatchedDataDict,
        batch: BatchedDataDict,
        step: int,
        *,
        capture_input_loader: Callable[[int], BatchedDataDict] | None = None,
    ) -> None:
        """Check numeric parity and optionally load one full row for capture.

        The loader receives an index into ``data`` and must return that row's
        original numeric and multimodal inputs before any loss-input changes.
        It is invoked only for the first-step or failed parity diagnostic.
        """
        generated = data["generation_logprobs"][:, 1:].double()
        previous = data["prev_logprobs"][:, 1:].double()
        mask = data["token_mask"][:, 1:].bool() & data["sample_mask"].bool()[:, None]
        if generated.shape != previous.shape or mask.shape != generated.shape:
            raise ValueError("Raw logprob diagnostic shapes disagree")
        finite = torch.isfinite(generated) & torch.isfinite(previous)
        error = torch.where(mask, (generated - previous).abs(), 0.0)
        error = torch.where(mask & ~finite, math.inf, error)
        counts = mask.sum(dim=-1)
        sequence_error = torch.where(
            counts > 0, (torch.exp(error) * mask).sum(dim=-1) / counts.clamp_min(1), 1.0
        )
        max_abs = error.max().item()
        max_sequence = sequence_error.max().item()
        failed = (
            max_abs > self.config.max_abs_error
            or max_sequence > self.config.max_sequence_mult_prob_error
        )
        # The scalar summary is tiny; input capture is only first step or failure.
        summary: dict[str, Any] = {
            "step": step,
            "parity_passed": not failed,
            "max_abs_logprob_error": max_abs if math.isfinite(max_abs) else "nonfinite",
            "max_sequence_mult_prob_error": (
                max_sequence if math.isfinite(max_sequence) else "nonfinite"
            ),
            "generated_token_count": int(counts.sum()),
            "limits": self.config.model_dump(),
            "policy_update_started": False,
            "sample_mask_modified": False,
            "training_state_saved": False,
        }
        if failed or step == 1:
            # A sparse token outlier can exceed the absolute limit while a
            # different, passing row has the largest sequence-average error.
            row = int(
                error.amax(dim=-1).argmax()
                if max_abs > self.config.max_abs_error
                else sequence_error.argmax()
            )
            token_index = int(error[row].argmax()) + 1
            selected = (
                data.select_indices([row])
                if capture_input_loader is None
                else capture_input_loader(row)
            )
            inputs: dict[str, Any] = {
                key: selected[key]
                for key in (
                    "input_ids",
                    "input_lengths",
                    "generation_logprobs",
                    "prev_logprobs",
                    "token_mask",
                    "sample_mask",
                )
            }
            inputs.update(selected.get_multimodal_dict(as_tensors=False))
            messages = [
                {
                    key: message[key]
                    for key in (
                        "role",
                        "token_ids",
                        "generation_logprobs",
                        "token_loss_mask",
                    )
                    if key in message
                }
                for message in batch["message_log"][row]
            ]
            identity = (
                batch["extra_env_info"][row] if "extra_env_info" in batch else None
            )
            summary.update(
                row_index=row,
                input_token_index=token_index,
                sample_id=None if identity is None else identity.get("sample_id"),
                token_id=int(data["input_ids"][row, token_index]),
                token_context=self.tokenizer.decode(
                    data["input_ids"][
                        row, max(0, token_index - 20) : token_index + 21
                    ].tolist()
                ),
            )
            metadata = {
                "summary": summary,
                "input_data": inputs,
                "message_log": messages,
                "identity": identity,
            }
            capture = write_input_capture(
                self.directory / f"step_{step:04d}_input.npz",
                metadata,
                self.config.max_capture_bytes,
            )
            summary["input_capture"] = capture
            summary["input_archive_bytes"] = capture["bytes"]
            summary["complete_multimodal_input_captured"] = True
        atomic_write(
            self.directory / f"step_{step:04d}.json",
            (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode(),
        )
        print("SVG_RAW_LOGPROB_GUARD " + json.dumps(summary), flush=True)
        if failed:
            raise RuntimeError(
                f"Raw logprob parity failed before policy update at step {step}; "
                f"diagnostics: {self.directory}"
            )
