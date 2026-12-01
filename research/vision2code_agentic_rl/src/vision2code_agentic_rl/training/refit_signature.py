"""Candidate exact byte audit using preallocated pinned memory on the caller stream."""

import hashlib
import threading

import torch

_G_STAGING: dict[int, tuple[torch.Tensor, torch.cuda.Event]] = {}
_G_LOCK = threading.RLock()


def prepare_staging(device: torch.device) -> None:
    """Allocate before refit collectives, without changing transmitted tensors."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    with _G_LOCK:
        if index not in _G_STAGING:
            _G_STAGING[index] = (
                torch.empty(
                    4 * 1024 * 1024, dtype=torch.uint8, device="cpu", pin_memory=True
                ),
                torch.cuda.Event(),
            )


def signature(tensor: torch.Tensor) -> dict:
    """Retain full raw SHA256; wait only for this stream's pinned D2H copy."""
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    digest = hashlib.sha256()
    if raw.device.type == "cuda":
        prepare_staging(raw.device)
        index = raw.device.index
        with _G_LOCK:
            staging, event = _G_STAGING[index]
            stream = torch.cuda.current_stream(raw.device)
            for offset in range(0, raw.numel(), staging.numel()):
                length = min(staging.numel(), raw.numel() - offset)
                staging[:length].copy_(raw[offset : offset + length], non_blocking=True)
                event.record(stream)
                event.synchronize()
                digest.update(memoryview(staging[:length].numpy()))
    else:
        digest.update(memoryview(raw.cpu().numpy()))
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "bytes": tensor.numel() * tensor.element_size(),
        "sha256": digest.hexdigest(),
    }
