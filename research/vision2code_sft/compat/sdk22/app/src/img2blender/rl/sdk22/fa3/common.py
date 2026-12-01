"""Explicit FA3 API contract shared by learner and rollout candidates.

Candidate only. Native FA3 autograd is retained; no FA2 or eager fallback.
"""
import os
import torch

MODES = ('native', 'preserve_k', 'split1', 'split1_nopack', 'absolute128')


def learner_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                   max_seqlen_k, dropout_p=0., softmax_scale=None, causal=False,
                   deterministic=True, **kwargs):
    from flash_attn_interface import flash_attn_varlen_func
    assert dropout_p == 0 and not kwargs, kwargs
    mode = os.environ.get('FA3_CONTRACT', 'native')
    assert mode in MODES
    if mode == 'absolute128' and causal:
        assert cu_seqlens_q.numel() == cu_seqlens_k.numel() == 2
        assert q.shape[0] == max_seqlen_q and k.shape[0] == v.shape[0] == max_seqlen_k
        left = (max_seqlen_k - max_seqlen_q) % 128
        right = (-max_seqlen_k) % 128
        qp = torch.nn.functional.pad(q, (0,0,0,0,left,right))
        kp = torch.nn.functional.pad(k, (0,0,0,0,0,right))
        vp = torch.nn.functional.pad(v, (0,0,0,0,0,right))
        cq = torch.arange(2,device=q.device,dtype=torch.int32)*len(qp)
        ck = torch.arange(2,device=k.device,dtype=torch.int32)*len(kp)
        result = flash_attn_varlen_func(qp,kp,vp,cq,ck,len(qp),len(kp),
            softmax_scale=softmax_scale,causal=True,num_splits=1,pack_gqa=False,deterministic=deterministic)
        return result[left:left+len(q)]
    return flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k, softmax_scale=softmax_scale, causal=causal,
        num_splits=1, pack_gqa=False if mode == 'split1_nopack' else None,
        deterministic=deterministic)


def direct_forward(*, q, k, v, cu_seqlens_q, max_seqlen_q, max_seqlen_k,
                   cu_seqlens_k=None, seqused_k=None, block_table=None,
                   softmax_scale=None, causal=False, num_splits=0,
                   pack_gqa=None, out=None, scheduler_metadata=None,
                   q_descale=None, k_descale=None, v_descale=None):
    # Import registers the PPU FA3 custom operators. This is the same forward
    # operator used by the training interface, with paged KV support added.
    import flash_attn_interface
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert (cu_seqlens_k is None) != (seqused_k is None)
    scale = q.shape[-1] ** -.5 if softmax_scale is None else softmax_scale
    result = torch.ops.flash_attn_3.fwd(
        q, k, v, None, None, None, out,
        cu_seqlens_q, cu_seqlens_k, None, None, seqused_k,
        max_seqlen_q, max_seqlen_k, block_table,
        None, None, None, None, None, q_descale, k_descale, v_descale,
        scale, causal, -1, -1, 0, 0., True,
        scheduler_metadata, num_splits, pack_gqa, 0, None)
    return result[0]


def serving_forward(mode, **kw):
    assert mode in MODES
    if mode == 'absolute128':
        from img2blender.rl.sdk22.fa3.query_padding import padded_call
        if kw.get('block_table') is None:
            # Diagnostic contiguous path: each request is an explicit independent sequence.
            cq=kw['cu_seqlens_q'];ck=kw['cu_seqlens_k']
            # Static lengths in this operator probe; production learner uses one CP segment.
            batch=cq.numel()-1;nq=kw['max_seqlen_q'];nk=kw['max_seqlen_k']
            return torch.cat([learner_varlen(kw['q'][i*nq:(i+1)*nq],kw['k'][i*nk:(i+1)*nk],kw['v'][i*nk:(i+1)*nk],cq[:2],ck[:2],nq,nk,causal=True) for i in range(batch)])
        kw=dict(kw,num_splits=1,pack_gqa=False,scheduler_metadata=None)
        return padded_call(direct_forward,**kw)
    if mode == 'native':
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        return flash_attn_varlen_func(**kw, fa_version=3)
    if mode in ('split1', 'split1_nopack', 'absolute128'):
        kw['num_splits'] = 1
    if mode == 'split1_nopack':
        kw['pack_gqa'] = False
    return direct_forward(**kw)
