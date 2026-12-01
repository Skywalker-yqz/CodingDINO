# SPDX-License-Identifier: Apache-2.0
"""BF16 transport with FP64 summation for small TP4 decode collectives."""

from typing import Any, cast

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_four(
    gathered: tl.tensor, output: tl.tensor, count: tl.constexpr, block: tl.constexpr
) -> None:
    index = tl.program_id(0) * block + tl.arange(0, block)
    a = tl.load(gathered + index, index < count, 0).to(tl.float64)
    b = tl.load(gathered + count + index, index < count, 0).to(tl.float64)
    c = tl.load(gathered + 2 * count + index, index < count, 0).to(tl.float64)
    d = tl.load(gathered + 3 * count + index, index < count, 0).to(tl.float64)
    # Match PyTorch's FP64 -> FP32 -> BF16 conversion. Direct FP64 -> BF16
    # rounding differs near ties, even though the FP64 sums are identical.
    rounded = ((a + b) + (c + d)).to(tl.float32).to(output.dtype.element_ty)
    tl.store(output + index, rounded, index < count)


@torch.library.custom_op("svg_align::tp4_sum", mutates_args=())
def tp4_sum(x: torch.Tensor, group_name: str) -> torch.Tensor:
    """Sum TP4 partials in FP64, using BF16 transport for small collectives."""
    # vLLM's own collective custom ops use this named-group registry too.
    from vllm.distributed.parallel_state import _groups

    group = _groups[group_name]()
    if group is None or group.world_size != 4 or group.device_communicator is None:
        raise RuntimeError("TP4 sum requires a live four-rank device communicator")
    communicator = group.device_communicator
    # Keep shape-dependent dispatch inside the opaque op, outside Dynamo.
    gathered = communicator.custom_all_gather(x) if x.numel() <= 128 * 5120 else None
    if gathered is None:
        return communicator.all_reduce(x.double()).to(x.dtype)
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    # The launch API takes Torch tensors/ints, not the JIT body's Triton types.
    cast(Any, _sum_four)[(triton.cdiv(x.numel(), 256),)](
        gathered, output, x.numel(), 256
    )
    return output


@tp4_sum.register_fake
def _fake_tp4_sum(x: torch.Tensor, group_name: str) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)
