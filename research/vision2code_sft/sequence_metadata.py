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

"""Bounded, version-aware caches for immutable packed-sequence metadata.

No activations, logits, masks or model results are cached. A changed tensor
version or identity is downloaded and validated again, including during
checkpoint recomputation. Original GPU tensors remain the execution inputs.
"""
from collections import OrderedDict
import time
import weakref


class SequenceMetadata:
    def __init__(self, capacity=128):
        self.capacity = capacity
        self.rows = OrderedDict()
        self.downloads = self.hits = 0
        self.download_seconds = 0.0

    def bounds(self, tensor):
        key = id(tensor)
        row = self.rows.get(key)
        version = tensor._version
        if row is not None and row[0]() is tensor and row[1] == version:
            self.rows.move_to_end(key)
            self.hits += 1
            return row[2]
        import torch
        if tensor.ndim != 1 or tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError('Packed lengths must be a one-dimensional integer tensor')
        start = time.monotonic()
        values = tuple(tensor.detach().cpu().tolist())
        self.download_seconds += time.monotonic() - start
        if not values or values[0] != 0 or any(a > b for a, b in zip(values, values[1:])):
            raise ValueError('Invalid cumulative packed-sequence lengths')
        self.rows[key] = (weakref.ref(tensor), version, values)
        self.rows.move_to_end(key)
        while len(self.rows) > self.capacity:
            self.rows.popitem(last=False)
        self.downloads += 1
        return values

    def resolve(self, padded, actual, total, name, cp_size=1):
        tensor = padded if padded is not None else actual
        bounds = self.bounds(tensor)
        if bounds[-1] != total:
            raise ValueError(f'GDN: {name}[-1]={bounds[-1]} does not match total_sequence_length={total}')
        if any((b - a) % cp_size for a, b in zip(bounds, bounds[1:])):
            raise ValueError(f'Packed sequence length not divisible by cp_size={cp_size}')
        return tensor

    def statistics(self):
        return dict(downloads=self.downloads, hits=self.hits,
                    download_seconds=self.download_seconds, live_entries=len(self.rows))


CACHE = SequenceMetadata()
CONSTANTS = OrderedDict()


def cp_forward(self, query, key, value, attention_mask, attn_mask_type,
               attention_bias=None, packed_seq_params=None, **kwargs):
    """Original full-KV/partitioned-Q arithmetic, with cached metadata only."""
    import torch
    import torch.distributed as dist
    from torch.distributed.nn.functional import all_gather
    from megatron.core import parallel_state as ps
    from img2blender.rl.sdk22.shared import native_cp_fullkv as native
    p = packed_seq_params
    assert p is not None and p.qkv_format == 'thd'
    assert attention_bias is None and attention_mask is None
    assert 'causal' in str(attn_mask_type) and self.config.attention_dropout == 0.0
    assert getattr(p, 'local_cp_size', None) is None
    assert query.ndim == key.ndim == value.ndim == 3
    assert query.dtype == key.dtype == value.dtype == torch.bfloat16
    group = ps.get_context_parallel_group()
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    cq = p.cu_seqlens_q_padded if p.cu_seqlens_q_padded is not None else p.cu_seqlens_q
    ck = p.cu_seqlens_kv_padded if p.cu_seqlens_kv_padded is not None else p.cu_seqlens_kv
    bounds = CACHE.bounds(cq)
    assert bounds == CACHE.bounds(ck)
    assert bounds[-1] == len(query) * world
    lengths = tuple(b - a for a, b in zip(bounds, bounds[1:]))
    assert all(n % (2 * world) == 0 for n in lengths)
    constants_key = (lengths, world, rank, query.device)
    constants = CONSTANTS.get(constants_key)
    if constants is None:
        constants = []
        for n in lengths:
            chunk = n // (2 * world)
            for part in (rank, 2 * world - 1 - rank):
                end = (part + 1) * chunk
                constants.append((torch.tensor([0, chunk], device=query.device, dtype=torch.int32),
                                  torch.tensor([0, end], device=query.device, dtype=torch.int32)))
        CONSTANTS[constants_key] = constants
        while len(CONSTANTS) > 128:
            CONSTANTS.popitem(last=False)
    else:
        CONSTANTS.move_to_end(constants_key)
    gathered_k = all_gather(key.contiguous(), group=group)
    gathered_v = all_gather(value.contiguous(), group=group)
    result, offset, ci = [], 0, 0
    for n in lengths:
        chunk = n // (2 * world)
        local = chunk * 2
        def ordered(xs):
            parts = [None] * (2 * world)
            for r, x in enumerate(xs):
                parts[r] = x[offset:offset + chunk]
                parts[2 * world - 1 - r] = x[offset + chunk:offset + local]
            return torch.cat(parts)
        kk, vv = ordered(gathered_k), ordered(gathered_v)
        for j, part in enumerate((rank, 2 * world - 1 - rank)):
            end = (part + 1) * chunk
            cuq, cuk = constants[ci]
            ci += 1
            result.append(native.flash_attn_varlen_func(
                query[offset + j * chunk:offset + (j + 1) * chunk], kk[:end], vv[:end],
                cuq, cuk, chunk, end, dropout_p=0.0,
                softmax_scale=self._fullkv_softmax_scale, causal=True, deterministic=True))
        offset += local
    assert offset == len(query)
    return torch.cat(result).reshape(len(query), -1)


def install(model):
    from types import MethodType
    from megatron.core.ssm.gated_delta_net.common import _GDNBase
    def resolve(self, padded, actual, total, name, cp_size=1):
        return CACHE.resolve(padded, actual, total, name, cp_size)
    _GDNBase._resolve_cu_seqlens = resolve
    changed = []
    for name, module in model.named_modules():
        if 'language_model' in name and name.endswith('self_attention.core_attention'):
            module.forward = MethodType(cp_forward, module)
            changed.append(name)
    assert changed
    return dict(modules=changed, capacity=128, tensor_version_checked=True,
                model_arithmetic='original full-KV and FA3', cached_model_outputs=False)
