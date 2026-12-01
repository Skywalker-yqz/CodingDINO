# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One bounded CP K/V autograd operation with completed communications.

Full-KV contents, mirrored query partitions and FA3 remain unchanged. Coupling
K and V makes their backward communication order independent of graph-ready
ordering, and never leaves an outstanding CP reduction for a TP phase.
"""
import hashlib
import inspect
import textwrap
from types import MethodType

import torch
import torch.distributed as dist

MAX_COMMUNICATION_BYTES = 64 * 1024 * 1024


class _GatherKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, key, value, group):
        if key.shape != value.shape or key.dtype != value.dtype or key.device != value.device:
            raise ValueError("CP K/V shape, dtype and device must match")
        if not key.is_floating_point() or key.numel() == 0:
            raise ValueError("CP K/V must be nonempty floating-point tensors")
        if key.device.type != "cuda":
            raise ValueError("CP transport is qualified for CUDA/PPU tensors only")
        world = dist.get_world_size(group)
        if world != 2:
            raise ValueError("Paired CP transport is currently qualified for CP2 only")
        ctx.group, ctx.world, ctx.shape = group, world, tuple(key.shape)
        packed = torch.stack((key, value)).contiguous().reshape(-1)
        output = torch.empty((world, packed.numel()), dtype=key.dtype, device=key.device)
        block = max(1, MAX_COMMUNICATION_BYTES // (world * key.element_size()))
        with torch.cuda.device(key.device):
            for start in range(0, packed.numel(), block):
                end = min(start + block, packed.numel())
                received = torch.empty((world, end-start), dtype=key.dtype, device=key.device)
                dist.all_gather_into_tensor(received.reshape(-1), packed[start:end], group=group)
                torch.cuda.synchronize()
                output[:, start:end].copy_(received)
            torch.cuda.synchronize()
        return output.reshape(world, 2, *key.shape)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        flat = grad_output.contiguous().reshape(ctx.world, -1)
        output = torch.empty(flat.shape[1], device=flat.device, dtype=flat.dtype)
        block = max(1, MAX_COMMUNICATION_BYTES // (ctx.world * flat.element_size()))
        with torch.cuda.device(flat.device):
            for start in range(0, output.numel(), block):
                end = min(start + block, output.numel())
                send = flat[:, start:end].contiguous().reshape(-1)
                received = torch.empty(end-start, dtype=flat.dtype, device=flat.device)
                dist.reduce_scatter_tensor(received, send, group=ctx.group, op=dist.ReduceOp.SUM)
                torch.cuda.synchronize()
                output[start:end].copy_(received)
            torch.cuda.synchronize()
        result = output.reshape(2, *ctx.shape)
        return result[0], result[1], None


def gather_kv(key, value, group):
    output = _GatherKV.apply(key, value, group)
    return tuple(output[r, 0] for r in range(output.shape[0])), tuple(output[r, 1] for r in range(output.shape[0]))


def install(model):
    import sequence_metadata
    original = sequence_metadata.cp_forward
    source = textwrap.dedent(inspect.getsource(original))
    old = "    gathered_k = all_gather(key.contiguous(), group=group)\n    gathered_v = all_gather(value.contiguous(), group=group)"
    if source.count(old) != 1:
        raise ValueError("CP attention source differs from the qualified full-KV adapter")
    replacement = source.replace(old, "    gathered_k, gathered_v = _gather_kv(key, value, group)")
    namespace = dict(original.__globals__, _gather_kv=gather_kv)
    exec(compile(replacement, __file__ + ":cp_forward", "exec"), namespace)
    names = []
    for name, module in model.named_modules():
        if "language_model" in name and name.endswith("self_attention.core_attention"):
            module.forward = MethodType(namespace["cp_forward"], module)
            names.append(name)
    if not names:
        raise ValueError("No CP full-KV attention modules found")
    return dict(policy="paired_kv_synchronous_bounded_v1", modules=names,
                original_cp_forward_sha256=hashlib.sha256(source.encode()).hexdigest(),
                max_communication_bytes=MAX_COMMUNICATION_BYTES,
                arithmetic="original full KV, mirrored Q partitions and FA3; native SUM gradients",
                higher_order_gradients_supported=False)
