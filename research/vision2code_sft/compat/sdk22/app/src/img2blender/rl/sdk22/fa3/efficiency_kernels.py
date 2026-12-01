"""Candidate kernels; numerical gates decide acceptance, never relaxed tolerances."""
import torch
import triton
import triton.language as tl

def small_matmul(a,b):
    from vllm.model_executor.layers.batch_invariant import matmul_kernel_persistent
    assert a.dtype==b.dtype==torch.bfloat16
    m,k=a.shape;_,n=b.shape
    c=torch.empty((m,n),device=a.device,dtype=a.dtype)
    sms=torch.cuda.get_device_properties(a.device).multi_processor_count
    matmul_kernel_persistent[(min(sms,triton.cdiv(m,16)*triton.cdiv(n,128)),)](
        a,b,c,None,m,n,k,*a.stride(),*b.stride(),*c.stride(),NUM_SMS=sms,
        A_LARGE=a.numel()>2**31,B_LARGE=b.numel()>2**31,C_LARGE=c.numel()>2**31,HAS_BIAS=False,
        BLOCK_SIZE_M=16,BLOCK_SIZE_N=128,BLOCK_SIZE_K=64,GROUP_SIZE_M=8,num_stages=3,num_warps=8)
    return c

@triton.jit
def _ordered(parts,out,N:tl.constexpr,W:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(parts+i,i<N,other=0).to(tl.float32)
    for r in range(1,W):
        y=tl.load(parts+r*N+i,i<N,other=0).to(tl.float32)
        x=(x+y).to(tl.bfloat16).to(tl.float32)
    tl.store(out+i,x,i<N)

def fused_rank_sum(parts):
    assert parts.dtype==torch.bfloat16 and parts.is_contiguous()
    out=torch.empty_like(parts[0]);n=out.numel()
    _ordered[(triton.cdiv(n,256),)](parts,out,n,parts.shape[0],256,enable_fp_fusion=False)
    return out

def fused_ordered_sum(x,group=None,block_rows=1024):
    import torch.distributed as dist
    w=dist.get_world_size(group)
    if w==1:return x
    flat=x.reshape(-1,x.shape[-1])
    if len(flat)>block_rows:
        from img2blender.rl.sdk22.shared.ordered_tp_reduce_v2 import ordered_sum
        return ordered_sum(x,group,block_rows)
    gathered=torch.empty((w,*flat.shape),dtype=x.dtype,device=x.device)
    dist.all_gather_into_tensor(gathered.view(-1,flat.shape[-1]),flat.contiguous(),group=group)
    return fused_rank_sum(gathered).reshape_as(x)
