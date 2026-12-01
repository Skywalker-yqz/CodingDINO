# SPDX-License-Identifier: Apache-2.0
"""Bounded CPU staging for HF checkpoints; model assignment stays ordered."""

from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import torch


def _materialize(item: tuple[str, torch.Tensor]) -> tuple[str, torch.Tensor]:
    name, tensor = item
    if tensor.device.type != "cpu":
        raise ValueError("Checkpoint staging requires CPU tensors")
    staged = torch.empty(
        tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True
    )
    staged.copy_(tensor)
    return name, staged


def prefetch_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Read at most four tensors ahead, preserving names, values and order."""
    source = iter(weights)
    pending = deque()
    with ThreadPoolExecutor(
        max_workers=4,
        initializer=torch.cuda.set_device,
        initargs=(torch.cuda.current_device(),),
    ) as pool:
        for _ in range(4):
            try:
                item = next(source)
            except StopIteration:
                break
            pending.append(pool.submit(_materialize, item))
        while pending:
            ready = pending.popleft().result()
            yield ready
            del ready
            try:
                item = next(source)
            except StopIteration:
                continue
            pending.append(pool.submit(_materialize, item))


@contextmanager
def parallel_weight_loading() -> Iterator[None]:
    """Stage safetensors only during this worker's synchronous model loading."""
    # vLLM is optional for CPU harness imports and unavailable in learner workers.
    from vllm.model_executor.model_loader import default_loader
    from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MTP

    original = default_loader.DefaultModelLoader.get_all_weights

    def iterator(
        loader: Any, model_config: Any, model: Any
    ) -> Iterator[tuple[str, torch.Tensor]]:
        strategy = loader.load_config.safetensors_load_strategy
        draft = isinstance(model, Qwen3_5MTP)
        if draft:
            # Match Qwen3_5MTP.load_weights before allocating CPU buffers.
            # Its shared embedding/head are required along with the MTP block.
            # Disable whole-checkpoint prefetch for this small subset.
            loader.load_config.safetensors_load_strategy = "lazy"
        try:
            weights = original(loader, model_config, model)
            if draft:
                weights = (
                    (name, tensor)
                    for name, tensor in weights
                    if name.startswith("mtp.")
                    or "embed_tokens" in name
                    or "lm_head" in name
                )
            yield from prefetch_weights(weights)
        finally:
            loader.load_config.safetensors_load_strategy = strategy

    default_loader.DefaultModelLoader.get_all_weights = iterator
    try:
        yield
    finally:
        default_loader.DefaultModelLoader.get_all_weights = original
