"""Opt-in compiler boundary around the existing fixed FLA L2 kernels.

No alternative norm formula, epsilon, dtype, or launch configuration. Keeping
the forward opaque prevents a surrounding GDN compiler region changing it.
"""
import importlib
import hashlib
from pathlib import Path

import torch


@torch.library.custom_op('img2blender_gdn_l2::forward',mutates_args=())
def forward(x:torch.Tensor,eps:float)->tuple[torch.Tensor,torch.Tensor]:
    assert x.dtype==torch.bfloat16 and x.shape[-1]==128
    module=importlib.import_module('fla.modules.l2norm')
    assert getattr(module.l2norm_fwd,'_fixed_launch_contract',False)
    return module.l2norm_fwd(x.contiguous(),eps,None)


@forward.register_fake
def fake(x,eps):
    return (torch.empty_like(x.contiguous()),
            torch.empty(x.shape[:-1],device=x.device,dtype=torch.float32))


def setup(ctx,inputs,output):
    y,std=output
    ctx.save_for_backward(y,std)
    ctx.eps=inputs[1]
    ctx.mark_non_differentiable(std)


@torch.library.custom_op('img2blender_gdn_l2::backward',mutates_args=())
def backward_op(y:torch.Tensor,std:torch.Tensor,dy:torch.Tensor,eps:float)->torch.Tensor:
    module=importlib.import_module('fla.modules.l2norm')
    return module.l2norm_bwd(y,std,dy,eps)


@backward_op.register_fake
def fake_backward(y,std,dy,eps):
    return torch.empty_like(y.contiguous())


def backward(ctx,dy,dstd):
    y,std=ctx.saved_tensors
    return backward_op(y,std,dy,ctx.eps),None


forward.register_autograd(backward,setup_context=setup)


def l2norm(x,eps=1e-6,output_dtype=None):
    assert output_dtype is None or output_dtype==x.dtype
    return forward(x,float(eps))[0]


def receipt():
    from img2blender.rl.sdk22.shared import fixed_fla_l2
    return dict(opaque=True,formula='existing fixed FLA L2 forward/backward',bf16=True,
                forward_op='img2blender_gdn_l2::forward',backward_op='img2blender_gdn_l2::backward',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                fixed_launch_source_sha256=hashlib.sha256(Path(fixed_fla_l2.__file__).read_bytes()).hexdigest())


def install_native():
    from img2blender.rl.sdk22.shared.fixed_fla_l2 import install
    install()
    from megatron.core.ssm.gated_delta_net import common
    common.l2norm=l2norm
    assert common.l2norm is l2norm
    return receipt()


def install_rollout():
    from img2blender.rl.sdk22.serving import gdn_contract
    gdn_contract.l2norm=l2norm
    assert gdn_contract.l2norm is l2norm
    return receipt()
