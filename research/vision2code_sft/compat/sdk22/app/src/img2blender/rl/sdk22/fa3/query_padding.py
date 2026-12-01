"""Prefix-pad Q per request. Real causal positions remain Klen-Qlen+i.
Not qualified for sliding windows, custom masks or attention sinks.
"""
import torch

def padded_call(fn,**kw):
    assert kw.get('causal') is True
    assert kw.get('mask_mod') is None and kw.get('s_aux') is None
    window=kw.get('window_size')
    assert window is None or (isinstance(window,(tuple,list)) and tuple(window)==(-1,-1)), f'Unsupported window: {window!r}'
    assert not kw.get('return_softmax_lse',False)
    q=kw['q'];cu=kw['cu_seqlens_q'];batch=cu.numel()-1
    assert kw.get('seqused_k') is not None and kw['k'].shape[1]%128==0
    used=kw['seqused_k'];rounded=((used+127)//128)*128
    suffix=rounded-used
    cap=((kw['max_seqlen_q']+254)//128)*128
    lengths=cu[1:]-cu[:-1]
    pos=torch.arange(cap,device=q.device)[None,:]
    relative=pos-(cap-suffix[:,None]-lengths[:,None])
    valid=(relative>=0)&(relative<lengths[:,None])
    idx=(cu[:-1,None]+relative).clamp(0,q.shape[0]-1).long()
    padded=torch.where(valid[...,None,None],q[idx],0).reshape(batch*cap,*q.shape[1:])
    args=dict(kw);original_out=args.pop('out',None)
    args.update(q=padded,cu_seqlens_q=torch.arange(batch+1,device=q.device,dtype=torch.int32)*cap,max_seqlen_q=cap,seqused_k=rounded,max_seqlen_k=((kw['max_seqlen_k']+127)//128)*128,scheduler_metadata=None)
    result=fn(**args)
    assert isinstance(result,torch.Tensor), 'Tuple/LSE path needs separate support'
    real=torch.arange(q.shape[0],device=q.device)
    owners=torch.bucketize(real,cu[1:].contiguous(),right=True).clamp(max=batch-1)
    source=owners*cap+(cap-suffix[owners]-lengths[owners])+(real-cu[owners])
    restored=result[source.long()]
    if original_out is not None:original_out.copy_(restored);return original_out
    return restored
