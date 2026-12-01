"""Opt-in shared FLA L2 launch contract; preserve existing autograd formula.
No model-specific inputs, ranks, lengths or captured values are special-cased.
"""
import torch
from img2blender.rl.sdk22.serving.components import ENABLED
FUSION = "l2nofma" not in ENABLED
import triton
from triton.runtime.jit import JITFunction

def _kernel(fn):
    while not isinstance(fn,JITFunction):fn=fn.fn
    return fn

def install():
    import importlib
    module=importlib.import_module('fla.modules.l2norm')
    if getattr(module.l2norm_fwd,'_fixed_launch_contract',False):return
    fwd=_kernel(module.l2norm_fwd_kernel);bwd=_kernel(module.l2norm_bwd_kernel)
    fwd1=_kernel(module.l2norm_fwd_kernel1);bwd1=_kernel(module.l2norm_bwd_kernel1)
    def forward(x,eps=1e-6,output_dtype=None):
        shape=x.shape;flat=x.contiguous().view(-1,shape[-1]);t,d=flat.shape
        y=torch.empty_like(flat,dtype=output_dtype or x.dtype);std=torch.empty((t,),device=x.device,dtype=torch.float32)
        bd=triton.next_power_of_2(d)
        if bd>65536//x.element_size():raise ValueError('Unsupported L2 feature width')
        if t:
            if d<=512:fwd[(triton.cdiv(t,32),)](flat,y,std,eps,t,d,bd,triton.cdiv(t,65536),32,num_warps=4,enable_fp_fusion=FUSION)
            else:fwd1[(t,)](flat,y,std,eps,d,bd,num_warps=4,enable_fp_fusion=FUSION)
        return y.view(shape),std.view(shape[:-1])
    def backward(y,rstd,dy,eps=1e-6):
        shape=y.shape;y=y.contiguous().view(-1,shape[-1]);dy=dy.contiguous().view_as(y);std=rstd.contiguous().view(-1)
        t,d=y.shape;bd=triton.next_power_of_2(d);dx=torch.empty_like(y)
        if bd>65536//y.element_size():raise ValueError('Unsupported L2 feature width')
        if t:
            if d<=512:bwd[(triton.cdiv(t,32),)](y,std,dy,dx,eps,t,d,bd,triton.cdiv(t,65536),32,num_warps=4,enable_fp_fusion=FUSION)
            else:bwd1[(t,)](y,std,dy,dx,eps,d,bd,num_warps=4,enable_fp_fusion=FUSION)
        return dx.view(shape)
    forward._fixed_launch_contract=True
    module.l2norm_fwd=forward;module.l2norm_bwd=backward
