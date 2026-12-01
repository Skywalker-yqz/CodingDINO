# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License"); https://www.apache.org/licenses/LICENSE-2.0
"""Inference candidate for native-compatible four-tap positional interpolation.

Only grid metadata is cached. Learned embedding weights are read every call.
The opaque boundary preserves the learner's materialized BF16 additions under
outer torch.compile/CUDA Graph. This is not registered for learner autograd.
"""
import torch


@torch.library.custom_op('blender_align::vision_four_tap',mutates_args=())
def four_tap(weight:torch.Tensor,indices:torch.Tensor,coefficients:torch.Tensor)->torch.Tensor:
    terms=torch.nn.functional.embedding(indices,weight)*coefficients[:,:,None]
    return ((terms[0]+terms[1])+terms[2])+terms[3]


@four_tap.register_fake
def _fake(weight,indices,coefficients):
    return torch.empty((indices.shape[1],weight.shape[1]),device=weight.device,dtype=weight.dtype)


def grid_metadata(height,width,side,device,dtype):
    # Match the learner's CPU float32 interpolation coordinate convention.
    hi=torch.linspace(0,side-1,height,dtype=torch.float32,device='cpu');wi=torch.linspace(0,side-1,width,dtype=torch.float32,device='cpu')
    hf=hi.long();wf=wi.long();hc=(hf+1).clamp(max=side-1);wc=(wf+1).clamp(max=side-1)
    dh=(hi-hf)[:,None];dw=(wi-wf)[None,:]
    indices=torch.stack([(hf[:,None]*side+wf).flatten(),(hf[:,None]*side+wc).flatten(),(hc[:,None]*side+wf).flatten(),(hc[:,None]*side+wc).flatten()])
    coeff=torch.stack([((1-dh)*(1-dw)).flatten(),((1-dh)*dw).flatten(),(dh*(1-dw)).flatten(),(dh*dw).flatten()])
    return indices.to(device=device),coeff.to(device=device,dtype=dtype)


def canonical_interpolate(self,grid_thw):
    if torch.is_tensor(grid_thw):grid_thw=grid_thw.tolist()
    weight=self.pos_embed.weight;side=self.num_grid_per_side;merge=self.spatial_merge_size
    if not hasattr(self,'_canonical_position_metadata'):self._canonical_position_metadata={}
    cache=self._canonical_position_metadata;outputs=[]
    for t,h,w in grid_thw:
        key=(int(h),int(w),side,str(weight.device),weight.dtype)
        if key not in cache:
            # Bound metadata growth in long-lived multimodal workers.
            if len(cache)>=256:cache.pop(next(iter(cache)))
            cache[key]=grid_metadata(h,w,side,weight.device,weight.dtype)
        indices,coeff=cache[key];value=four_tap(weight,indices,coeff)
        outputs.append(value.repeat(t,1).view(t,h//merge,merge,w//merge,merge,-1).permute(0,1,3,2,4,5).flatten(0,4))
    return torch.cat(outputs,dim=0)
