# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License"); https://www.apache.org/licenses/LICENSE-2.0
"""Pure visual RoPE candidate operators, independent of worker initialization."""
import torch
from img2blender.rl.sdk22.serving.diagnostic_vision_rotary import apply_rotary

def frequencies(grids,head_dim,merge_size,device):
    dim=head_dim//2
    inv=1.0/(10000.0**(torch.arange(0,dim,2,dtype=torch.float32,device=device)/dim))
    seq=torch.arange(max(max(g[1:]) for g in grids),dtype=torch.float32,device=device)
    table=torch.outer(seq,inv);positions=[]
    for t,h,w in grids:
        br=torch.arange(h//merge_size,device=device);bc=torch.arange(w//merge_size,device=device);inner=torch.arange(merge_size,device=device)
        row=(br[:,None,None,None]*merge_size+inner[None,None,:,None]).expand(h//merge_size,w//merge_size,merge_size,merge_size).reshape(-1)
        col=(bc[None,:,None,None]*merge_size+inner[None,None,None,:]).expand(h//merge_size,w//merge_size,merge_size,merge_size).reshape(-1)
        positions.append(torch.stack([row,col],dim=-1).repeat(t,1))
    value=table[torch.cat(positions)].flatten(1)
    return value.cos(),value.sin()



@torch.library.custom_op('blender_align::vision_rotary_fp32',mutates_args=())
def rotate(x:torch.Tensor,cos:torch.Tensor,sin:torch.Tensor)->torch.Tensor:
    assert cos.dtype==sin.dtype==torch.float32
    return apply_rotary(x.float(),cos,sin,interleaved=False).to(x.dtype)


@rotate.register_fake
def fake(x,cos,sin):return torch.empty(x.shape,device=x.device,dtype=x.dtype)
