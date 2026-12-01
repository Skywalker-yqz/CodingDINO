# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact bounded SP activation copies; complete calling stream, not unrelated pipeline streams."""
import os

def bounded_activation_gather(output, source, *, group=None, async_op=False):
    import torch
    import torch.distributed as dist
    if async_op:
        raise ValueError('Asynchronous parameter gather is not qualified')
    if not output.is_contiguous() or not source.is_contiguous():
        raise ValueError('Parameter buffers must be contiguous')
    if output.dtype != source.dtype or output.device != source.device:
        raise ValueError('Parameter gather dtype/device mismatch')
    world=dist.get_world_size(group)
    if output.numel()!=world*source.numel():
        raise ValueError('Parameter gather shape mismatch')
    shard=source.numel()
    maximum=int(os.environ.get('V2C_PARAM_GATHER_MAX_OUTPUT_BYTES',str(64*1024*1024)))
    chunk=max(1,maximum//(world*source.element_size()))
    dest=output.view(world,shard)
    with torch.no_grad():
        for start in range(0,shard,chunk):
            end=min(shard,start+chunk)
            # Source may alias its own rank's output shard. Always stage a copy.
            local=source.reshape(-1)[start:end].clone()
            gathered=torch.empty((world,end-start),device=source.device,dtype=source.dtype)
            dist.all_gather_into_tensor(gathered.reshape(-1),local,group=group,async_op=False)
            if source.is_cuda:torch.cuda.current_stream(source.device).synchronize()
            dest[:,start:end].copy_(gathered)
        if output.is_cuda:torch.cuda.current_stream(output.device).synchronize()
    return None
