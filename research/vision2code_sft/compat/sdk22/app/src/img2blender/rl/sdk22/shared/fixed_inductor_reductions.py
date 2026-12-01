# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""Opt-in restart control: eliminate timing-based Inductor reduction selection.

This is not a claim of batch invariance: candidate lists can depend on shape.
Only generated reductions are affected; eager mode and model dtype are unchanged.
"""
RECORDS = []


def install():
    from torch._inductor.runtime import triton_heuristics as h
    if getattr(h.cached_autotune, '_fixed_reduction_launch', False):
        return
    original = h.cached_autotune

    def fixed(size_hints, configs, triton_meta, heuristic_type, filename=None,
              inductor_meta=None, custom_kernel=False):
        name = getattr(heuristic_type, 'name', str(heuristic_type))
        if name in ('REDUCTION', 'PERSISTENT_REDUCTION') and not custom_kernel:
            def order(c):
                return (tuple(sorted(c.kwargs.items())), c.num_warps, c.num_stages)
            chosen = sorted(configs,key=order)[0]
            inductor_meta = dict(inductor_meta or {})
            inductor_meta['dynamic_scale_rblock'] = False
            RECORDS.append(dict(kernel=inductor_meta.get('kernel_name'),type=name,
                                size_hints=size_hints,candidate_count=len(configs),
                                chosen=dict(kwargs=chosen.kwargs,num_warps=chosen.num_warps,
                                            num_stages=chosen.num_stages)))
            configs=[chosen]
        return original(size_hints,configs,triton_meta,heuristic_type,filename=filename,
                        inductor_meta=inductor_meta,custom_kernel=custom_kernel)

    fixed._fixed_reduction_launch = True
    h.cached_autotune = fixed
