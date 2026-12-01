# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""Explicit per-model candidate installation; importing this module changes nothing."""
import torch


@torch.compile(dynamic=True)
def late_round_norm(x, gate, weight, eps, zero_centered_gamma=False):
    dtype = x.dtype
    effective_weight = (weight + 1).to(weight.dtype) if zero_centered_gamma else weight
    xf, gf, wf = x.float(), gate.float(), effective_weight.float()
    normalized = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * wf
    return (normalized * torch.nn.functional.silu(gf)).to(dtype)


def apply_late_round_norm(self, x, gate):
    assert x.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16
    assert x.shape == gate.shape and x.shape[-1] == self.out_norm.weight.numel()
    return late_round_norm(x, gate, self.out_norm.weight, self.out_norm.eps,
                           self.out_norm.zero_centered_gamma)


def install_norm_policy(model):
    import hashlib
    import inspect
    import types
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet

    report=[]
    for name,module in model.named_modules():
        if not isinstance(module,GatedDeltaNet):
            continue
        before=module._apply_gated_norm.__func__
        module._apply_gated_norm=types.MethodType(apply_late_round_norm,module)
        assert module._apply_gated_norm.__func__ is apply_late_round_norm
        report.append(dict(name=name,before_module=before.__module__,before_name=before.__qualname__,
                           before_file=inspect.getsourcefile(before),
                           before_sha256=hashlib.sha256(inspect.getsource(before).encode()).hexdigest(),
                           after_module=apply_late_round_norm.__module__,
                           after_sha256=hashlib.sha256(inspect.getsource(apply_late_round_norm).encode()).hexdigest(),
                           effective=True))
    assert report, 'No actual native GDN modules were patched'
    return report
