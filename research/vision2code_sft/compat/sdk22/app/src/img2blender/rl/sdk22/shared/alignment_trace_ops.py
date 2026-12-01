# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
"""Graph-safe, read-only BF16 row fingerprints for locating divergent layers.

Fingerprints are a localization aid, never an alignment acceptance criterion.
The actual token logprobs and selected full tensors remain authoritative.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fingerprint(X, IDS, OUT, R: tl.constexpr, H: tl.constexpr,
                 S0: tl.constexpr, S1: tl.constexpr, LIMIT: tl.constexpr,
                 BLOCK: tl.constexpr):
    row = tl.program_id(0)
    target = tl.load(IDS + row)
    if (target >= 0) & (target < LIMIT):
        col = tl.arange(0, BLOCK)
        x = tl.load(X + row * S0 + col * S1, col < H, other=0)
        bits = x.to(tl.uint16, bitcast=True).to(tl.int64)
        weight = (col + 1).to(tl.int64)
        d0 = tl.sum(bits, 0)
        d1 = tl.sum(bits * weight, 0)
        d2 = tl.sum(bits * weight * weight, 0)
        tl.store(OUT + target * 3 + 0, d0)
        tl.store(OUT + target * 3 + 1, d1)
        tl.store(OUT + target * 3 + 2, d2)


@torch.library.custom_op('blender_trace::fingerprint_rows', mutates_args={'out'})
def fingerprint_rows(x: torch.Tensor, ids: torch.Tensor, out: torch.Tensor) -> None:
    assert x.dtype == torch.bfloat16 and x.ndim == 2
    assert ids.dtype == torch.int64 and ids.numel() >= x.shape[0]
    assert out.dtype == torch.int64 and out.ndim == 2 and out.shape[1] == 3
    _fingerprint[(x.shape[0],)](x, ids, out, x.shape[0], x.shape[1],
                              x.stride(0), x.stride(1), out.shape[0],
                              triton.next_power_of_2(x.shape[1]))


@fingerprint_rows.register_fake
def _fake_fingerprint_rows(x, ids, out):
    return None


@triton.jit
def _capture(X, IDS, SELECTED, OUT, H: tl.constexpr, S0: tl.constexpr,
             S1: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    row, slot = tl.program_id(0), tl.program_id(1)
    position = tl.load(IDS + row)
    selected = tl.load(SELECTED + slot)
    if (position >= 0) & (position == selected):
        col = tl.arange(0, BLOCK)
        x = tl.load(X + row * S0 + col * S1, col < H, other=0)
        tl.store(OUT + slot * H + col, x, col < H)


@torch.library.custom_op('blender_trace::capture_rows', mutates_args={'out'})
def capture_rows(x: torch.Tensor, ids: torch.Tensor, selected: torch.Tensor,
                 out: torch.Tensor) -> None:
    assert x.dtype == torch.bfloat16 and x.ndim == 2
    assert out.shape == (selected.numel(), x.shape[1])
    _capture[(x.shape[0], selected.numel())](
        x, ids, selected, out, x.shape[1], x.stride(0), x.stride(1),
        selected.numel(), triton.next_power_of_2(x.shape[1]))


@capture_rows.register_fake
def _fake_capture_rows(x, ids, selected, out):
    return None
