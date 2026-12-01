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

"""Defer gradient reduction without changing checkpoint bucket geometry."""
import hashlib
import json


def bucket_layout(model):
    rows = []
    for name, module in model.named_modules():
        if not hasattr(module, 'ddp_config'):
            continue
        buffers = getattr(module, 'buffers', ())
        if callable(buffers):
            raise ValueError('Expected native DDP gradient buffers')
        shapes = []
        for buffer in buffers:
            shapes.append(dict(elements=buffer.grad_data.numel(),
                buckets=[bucket.grad_data.numel() for bucket in buffer.buckets]))
        rows.append(dict(module=name, shapes=shapes))
    return rows


def defer_gradient_sync(model):
    before = bucket_layout(model)
    configs = {}
    for module in model.modules():
        cfg = getattr(module, 'ddp_config', None)
        if cfg is not None:
            configs[id(cfg)] = cfg
    if not configs or not before:
        raise ValueError('Missing native DDP configuration or bucket layout')
    for cfg in configs.values():
        if not cfg.use_distributed_optimizer:
            raise ValueError('Unexpected optimizer type')
        cfg.overlap_grad_reduce = False
        # Keep original parameter gather hooks and optimizer lifecycle.
    scheduling_configs = set()
    for module in model.modules():
        cfg = getattr(module, 'config', None)
        if cfg is not None and hasattr(cfg, 'grad_sync_func') and id(cfg) not in scheduling_configs:
            scheduling_configs.add(id(cfg))
            cfg.grad_sync_func = None
            cfg.no_sync_func = None
    after = bucket_layout(model)
    if before != after:
        raise ValueError('Gradient scheduling changed checkpoint bucket geometry')
    return dict(deferred_gradient_reduce=True, constructor_bucket_geometry_preserved=True,
        parameter_gather_unchanged=True, native_ddp_configurations=len(configs),
        pipeline_gradient_sync_hooks_cleared=len(scheduling_configs),
        bucket_layout_sha256=hashlib.sha256(json.dumps(after, sort_keys=True).encode()).hexdigest(),
        bucket_layout=after)
