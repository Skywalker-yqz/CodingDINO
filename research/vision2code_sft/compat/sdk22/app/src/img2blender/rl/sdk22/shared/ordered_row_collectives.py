"""Canonical BF16 TP row sums, including bounded-memory sequence-parallel scatter.

These are forward primitives. TE retains its original analytical backward.
"""
import torch
import torch.distributed as dist
from img2blender.rl.sdk22.shared.ordered_tp_reduce_v2 import ordered_rank_sum, ordered_sum

def ordered_reduce_scatter(x,group=None,block_rows=1024):
    world=dist.get_world_size(group)
    if world==1:return x
    if block_rows<=0 or x.shape[0]%world:raise ValueError('Invalid row tile or uneven sequence partition')
    shape=x.shape;width=shape[-1]
    parts=x.reshape(world,-1,width);local_rows=parts.shape[1]
    output=torch.empty((local_rows,width),device=x.device,dtype=x.dtype)
    for start in range(0,local_rows,block_rows):
        count=min(block_rows,local_rows-start)
        send=parts[:,start:start+count].contiguous().reshape(world*count,width)
        received=torch.empty_like(send)
        dist.all_to_all_single(received,send,group=group)
        output[start:start+count].copy_(ordered_rank_sum(received.view(world,count,width)))
    return output.reshape(shape[0]//world,*shape[1:])
