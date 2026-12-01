# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""Copy actual tensor rows without modifying inputs or forcing outer FX materialization."""
import torch
import triton
import triton.language as tl


@triton.jit
def _copy_rows(X, IDS, OUT, H: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
               LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    target = tl.load(IDS + row)
    if (target >= 0) & (target < LIMIT):
        col = tile * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(X + row * S0 + col * S1, col < H, other=0)
        tl.store(OUT + target * H + col, value, col < H)


@torch.library.custom_op('blender_trace::copy_tensor_rows', mutates_args={'out'})
def copy_tensor_rows(x: torch.Tensor, ids: torch.Tensor, out: torch.Tensor) -> None:
    assert x.ndim == out.ndim == 2 and x.dtype == out.dtype
    assert x.shape[1] == out.shape[1] and ids.numel() >= x.shape[0]
    assert x.dtype in (torch.bfloat16, torch.float32)
    _copy_rows[(x.shape[0], triton.cdiv(x.shape[1], 256))](
        x, ids, out, x.shape[1], x.stride(0), x.stride(1), out.shape[0], 256)


@copy_tensor_rows.register_fake
def _fake_copy(x, ids, out):
    return None
