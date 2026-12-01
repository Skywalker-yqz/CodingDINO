"""Deterministic rank-ordered TP sum, with replicated-output TP backward semantics.

Only for row-parallel partial outputs with replicated downstream loss. This is
not a generic differentiable distributed SUM (whose backward is another SUM).
"""
import torch
import torch.distributed as dist

@torch.library.custom_op("blender_align::ordered_bf16_rank_sum", mutates_args=())
def ordered_rank_sum(parts: torch.Tensor) -> torch.Tensor:
    out=parts[0].clone()
    for rank in range(1,parts.shape[0]):out=out+parts[rank]
    return out

@ordered_rank_sum.register_fake
def fake_rank_sum(parts):return torch.empty_like(parts[0])

def ordered_sum(x, group=None, block_rows=256):
    if block_rows <= 0:raise ValueError('block_rows must be positive')
    world=dist.get_world_size(group)
    if world == 1:return x
    shape=x.shape
    flat=x.reshape(-1,shape[-1])
    output=torch.empty_like(flat)
    for start in range(0,len(flat),block_rows):
        local=flat[start:start+block_rows].contiguous()
        gathered=torch.empty((world*len(local),local.shape[-1]),device=x.device,dtype=x.dtype)
        dist.all_gather_into_tensor(gathered,local,group=group)
        parts=gathered.view(world,*local.shape)
        summed=ordered_rank_sum(parts)
        output[start:start+len(local)].copy_(summed)
    return output.reshape(shape)

class _ReplicatedTPOutput(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,group,block_rows):return ordered_sum(x,group,block_rows)
    @staticmethod
    def backward(ctx,grad):return grad,None,None

def reduce_row_parallel(x,group=None,block_rows=256):
    return _ReplicatedTPOutput.apply(x,group,block_rows)
