# SPDX-License-Identifier: Apache-2.0
"""Promote TP sums without changing activation or parameter storage dtypes.

FP64 is available for BF16 parity: even FP32 summation order can place a sum
on opposite sides of a BF16 rounding boundary. FP32 remains the legacy default.
"""

from collections.abc import Callable
from functools import partial
from math import prod
from typing import Any

import torch

G_NATIVE_REDUCE: Callable[..., tuple[torch.Tensor, Any]] | None = None
G_NATIVE_ALLREDUCE: Callable[..., tuple[torch.Tensor, Any]] | None = None
G_FP32_PACK_BYTES = 128 * 1024**2


def _element_bytes(reduction_dtype: torch.dtype) -> int:
    if reduction_dtype not in {torch.float32, torch.float64}:
        raise ValueError("TP reduction dtype must be torch.float32 or torch.float64")
    return 8 if reduction_dtype == torch.float64 else 4


def fp32_all_reduce(
    native: Callable[..., tuple[torch.Tensor, Any]],
    inp: torch.Tensor,
    tp_group: Any,
    async_op: bool = False,
    *,
    reduction_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, Any]:
    """Cover non-sequence-parallel layers, including the Qwen vision tower."""
    element_bytes = _element_bytes(reduction_dtype)
    if inp.dtype not in {torch.bfloat16, torch.float16}:
        return native(inp, tp_group, async_op=async_op)
    if inp.numel() * element_bytes <= G_FP32_PACK_BYTES:
        output, handle = native(inp.to(reduction_dtype), tp_group, async_op=async_op)
        if handle is not None:
            handle.wait()
        return output.to(inp.dtype), None
    source = inp.reshape(-1)
    output = torch.empty_like(inp, memory_format=torch.contiguous_format)
    destination = output.view(-1)
    chunk_elements = G_FP32_PACK_BYTES // element_bytes
    if chunk_elements < 1:
        raise ValueError("One TP reduction element exceeds the workspace bound")
    for start in range(0, source.numel(), chunk_elements):
        reduced, handle = native(
            source[start : start + chunk_elements].to(reduction_dtype),
            tp_group,
            async_op=async_op,
        )
        if handle is not None:
            handle.wait()
        destination[start : start + chunk_elements].copy_(reduced)
        del reduced, handle
    return output, None


def fp32_reduce_scatter(
    native: Callable[..., tuple[torch.Tensor, Any]],
    inp: torch.Tensor,
    tp_group: Any,
    async_op: bool = False,
    *,
    reduction_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, Any]:
    """Finish a higher precision sum before narrowing its result.

    Transformer Engine exposes an optional asynchronous work handle. Casting a
    pending result would read its buffer too early, so a narrowed result always
    completes the communication first and returns no outstanding handle.
    """
    element_bytes = _element_bytes(reduction_dtype)
    if inp.dtype not in {torch.bfloat16, torch.float16}:
        return native(inp, tp_group, async_op=async_op)
    if inp.numel() * element_bytes <= G_FP32_PACK_BYTES:
        output, handle = native(inp.to(reduction_dtype), tp_group, async_op=async_op)
        if handle is not None:
            handle.wait()
        return output.to(inp.dtype), None

    # Match Transformer Engine's identity collective outside distributed runs.
    if not torch.distributed.is_initialized():
        return inp, None
    world_size = torch.distributed.get_world_size(tp_group)
    if world_size == 1:
        return inp, None
    if inp.shape[0] % world_size:
        raise ValueError("First dimension must be divisible by tensor parallel size")
    rows = inp.shape[0] // world_size
    packed_row_bytes = world_size * prod(inp.shape[1:]) * element_bytes
    chunk_rows = G_FP32_PACK_BYTES // packed_row_bytes
    if chunk_rows < 1:
        raise ValueError("One reduce-scatter row exceeds the TP workspace bound")
    output = inp.new_empty((rows, *inp.shape[1:]))
    for start in range(0, rows, chunk_rows):
        count = min(chunk_rows, rows - start)
        packed = torch.empty(
            (world_size * count, *inp.shape[1:]),
            dtype=reduction_dtype,
            device=inp.device,
        )
        # Each collective must contain the matching row interval from EVERY
        # destination rank's block. Contiguous input slices would scatter rows
        # to the wrong ranks. copy_ promotes directly into bounded workspace.
        for destination in range(world_size):
            packed[destination * count : (destination + 1) * count].copy_(
                inp[destination * rows + start : destination * rows + start + count]
            )
        reduced, handle = native(packed, tp_group, async_op=async_op)
        if handle is not None:
            handle.wait()
        output[start : start + count].copy_(reduced)
        # Drop the promoted input/output before allocating the next chunk.
        del packed, reduced, handle
    return output, None


def install_fp32_tp_reduction(
    *,
    reduction_dtype: torch.dtype = torch.float32,
) -> None:
    """Select the sum precision in this worker, preserving the original TE calls.

    The historical name/default is retained for existing launch configurations.
    Reinstalling with FP64 replaces the wrapper rather than nesting collectives.
    """
    _element_bytes(reduction_dtype)
    # Transformer Engine is optional for CPU-only harness and unit-test imports.
    import transformer_engine.pytorch.module.linear as te_linear

    global G_NATIVE_REDUCE, G_NATIVE_ALLREDUCE
    if G_NATIVE_REDUCE is None:
        G_NATIVE_REDUCE = te_linear.reduce_scatter_along_first_dim
    if G_NATIVE_ALLREDUCE is None:
        G_NATIVE_ALLREDUCE = te_linear.allreduce
    te_linear.reduce_scatter_along_first_dim = partial(
        fp32_reduce_scatter, G_NATIVE_REDUCE, reduction_dtype=reduction_dtype
    )
    te_linear.allreduce = partial(
        fp32_all_reduce, G_NATIVE_ALLREDUCE, reduction_dtype=reduction_dtype
    )
