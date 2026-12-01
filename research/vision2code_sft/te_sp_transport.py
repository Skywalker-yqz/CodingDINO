# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded synchronous sequence-parallel gathers for the BF16 PPU profile.

Preserve rank order and TE's (tensor, optional Work) contract. Complete every
chunk before issuing the next one; no tensor-parallel arithmetic is changed.
"""
import functools
import hashlib
import inspect
import os
import sys

_CONTRACT = None


def gather(inp, process_group, async_op=False, quantizer=None):
    """Return byte-exact gathered activations, with no outstanding async work."""
    import torch
    import torch.distributed as dist
    if _CONTRACT is None:
        raise RuntimeError("Install the TE activation transport before calling it")
    if _CONTRACT["completion_scope"] == "stream":
        from activation_stream_transport import bounded_activation_gather as bounded_gather
    else:
        from param_gather_transport import bounded_gather
    if quantizer is not None or type(inp) not in (torch.Tensor, torch.nn.Parameter):
        raise TypeError('Synchronous SP profile is qualified for ordinary BF16/FP32 tensors only')
    if inp.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise TypeError('Unsupported SP activation dtype')
    world = dist.get_world_size(process_group)
    if world == 1:
        return inp, None
    source = inp.contiguous()
    output = torch.empty((source.shape[0]*world, *source.shape[1:]), device=source.device, dtype=source.dtype)
    bounded_gather(output.reshape(-1), source.reshape(-1), group=process_group, async_op=False)
    return output, None


def install():
    """Replace TE gather aliases before model construction; reject API drift."""
    global _CONTRACT
    scope = os.environ["V2C_TE_SP_COMPLETION_SCOPE"]
    if scope not in ("device", "stream"):
        raise ValueError("Unknown TE activation gather completion scope")
    if _CONTRACT is not None:
        if _CONTRACT["completion_scope"] != scope:
            raise RuntimeError("TE completion scope changed in a running worker")
        return _CONTRACT
    import transformer_engine.pytorch.distributed as distributed
    from transformer_engine.pytorch.module import linear, layernorm_linear, layernorm_mlp
    original = distributed.gather_along_first_dim
    if list(inspect.signature(original).parameters) != ['inp', 'process_group', 'async_op', 'quantizer']:
        raise RuntimeError('TE gather signature changed; requalify this adapter')
    modules = [distributed, linear, layernorm_linear, layernorm_mlp]
    modules.extend(m for name,m in list(sys.modules.items())
                   if name.startswith('transformer_engine.') and m is not None)
    aliases = []
    replacement = functools.wraps(original)(gather)
    for module in modules:
        if getattr(module, 'gather_along_first_dim', None) is original:
            module.gather_along_first_dim = replacement
            aliases.append(module.__name__)
    if layernorm_linear.gather_along_first_dim is not replacement:
        raise RuntimeError('LayerNormLinear activation gather was not replaced')
    _CONTRACT = dict(policy='te_sp_bounded_scoped_v2', completion_scope=scope,
                     upstream_sha256=hashlib.sha256(inspect.getsource(original).encode()).hexdigest(),
                     max_output_bytes=int(os.environ['V2C_PARAM_GATHER_MAX_OUTPUT_BYTES']),
                     aliases=sorted(set(aliases)), arithmetic='rank-ordered byte-exact copies',
                     async_work_returned=False)
    return _CONTRACT
