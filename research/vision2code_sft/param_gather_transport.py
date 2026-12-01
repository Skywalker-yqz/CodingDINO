# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exact, bounded synchronous parameter all-gather for the PPU backend.

Only Megatron distributed-optimizer parameter synchronization is adapted.
Parameter values/order are copied exactly; gradients, optimizer and loss are unchanged.
"""
from contextlib import contextmanager
import hashlib
import inspect
import os
from pathlib import Path
import textwrap


@contextmanager
def serialized_context(group=None, async_ops=False):
    if async_ops:
        raise ValueError('This qualified parameter transport requires overlap_param_gather=False')
    yield None


def bounded_gather(output, source, *, group=None, async_op=False):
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
            if source.is_cuda:torch.cuda.synchronize(source.device)
            dest[:,start:end].copy_(gathered)
        if output.is_cuda:torch.cuda.synchronize(output.device)
    return None


def install():
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
    original=_ParamAndGradBucketGroup.start_param_sync
    if getattr(original,'_v2c_serial_gather',False):return original._v2c_contract
    source=textwrap.dedent(inspect.getsource(original))
    old='with _coalescing_manager('
    if source.count(old)!=1 or source.count('dist_all_gather_func(')!=1:
        raise ValueError('Upstream parameter-sync implementation changed; requalify adapter')
    patched=source.replace(old,'with _v2c_serialized_context(').replace('dist_all_gather_func(','_v2c_bounded_gather(')
    scope=dict(original.__globals__,_v2c_serialized_context=serialized_context,_v2c_bounded_gather=bounded_gather)
    exec(compile(patched,__file__+':qualified_native_start_param_sync','exec'),scope)
    replacement=scope['start_param_sync']
    replacement._v2c_serial_gather=True
    replacement._v2c_contract=dict(policy='serial_alias_safe_bounded_param_gather_v1',
        upstream_sha256=hashlib.sha256(source.encode()).hexdigest(),
        max_output_bytes=int(os.environ.get('V2C_PARAM_GATHER_MAX_OUTPUT_BYTES',str(64*1024*1024))),
        arithmetic='rank-ordered byte-exact copies; no reduction',overlap_required=False)
    _ParamAndGradBucketGroup.start_param_sync=replacement
    return replacement._v2c_contract
