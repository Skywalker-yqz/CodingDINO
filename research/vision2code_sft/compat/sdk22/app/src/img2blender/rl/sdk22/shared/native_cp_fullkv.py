"""Opt-in packed causal CP attention with complete KV and partitioned queries.
Prototype: rejects unsupported masking/layout instead of silently changing semantics.
"""
from types import MethodType
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from flash_attn import flash_attn_varlen_func

def forward(self,query,key,value,attention_mask,attn_mask_type,attention_bias=None,packed_seq_params=None,**kwargs):
 from megatron.core import parallel_state as ps
 p=packed_seq_params
 assert p is not None and p.qkv_format=='thd'
 assert attention_bias is None and attention_mask is None
 assert 'causal' in str(attn_mask_type)
 assert self.config.attention_dropout==0.0
 assert getattr(p,'local_cp_size',None) is None
 assert query.ndim==key.ndim==value.ndim==3
 assert query.dtype==key.dtype==value.dtype==torch.bfloat16
 group=ps.get_context_parallel_group();world=dist.get_world_size(group);rank=dist.get_rank(group)
 cq=p.cu_seqlens_q_padded if p.cu_seqlens_q_padded is not None else p.cu_seqlens_q
 ck=p.cu_seqlens_kv_padded if p.cu_seqlens_kv_padded is not None else p.cu_seqlens_kv
 assert torch.equal(cq,ck)
 bounds=cq.detach().cpu().tolist();assert bounds[0]==0 and bounds[-1]==len(query)*world
 lengths=[b-a for a,b in zip(bounds,bounds[1:])];assert all(n%(2*world)==0 for n in lengths)
 gathered_k=all_gather(key.contiguous(),group=group);gathered_v=all_gather(value.contiguous(),group=group)
 result=[];offset=0
 for n in lengths:
  chunk=n//(2*world);local=chunk*2
  def ordered(xs):
   parts=[None]*(2*world)
   for r,x in enumerate(xs):parts[r]=x[offset:offset+chunk];parts[2*world-1-r]=x[offset+chunk:offset+local]
   return torch.cat(parts)
  kk,vv=ordered(gathered_k),ordered(gathered_v)
  for j,part in enumerate([rank,2*world-1-rank]):
   end=(part+1)*chunk
   cuq=torch.tensor([0,chunk],device=query.device,dtype=torch.int32)
   cuk=torch.tensor([0,end],device=query.device,dtype=torch.int32)
   result.append(flash_attn_varlen_func(query[offset+j*chunk:offset+(j+1)*chunk],kk[:end],vv[:end],cuq,cuk,chunk,end,dropout_p=0.0,softmax_scale=self._fullkv_softmax_scale,causal=True,deterministic=True))
  offset+=local
 assert offset==len(query)
 return torch.cat(result).reshape(len(query),-1)

def install(model):
 names=[]
 for name,module in model.named_modules():
  if 'language_model' in name and name.endswith('self_attention.core_attention'):
   assert module.config.context_parallel_size>1
   scales=[getattr(module,k).softmax_scale for k in ["flash_attention","fused_attention","unfused_attention"]]
   assert all(float(x)==float(scales[0]) for x in scales) and float(scales[0])>0,(name,scales)
   module._fullkv_softmax_scale=float(scales[0])
   module.forward=MethodType(forward,module);names.append({"name":name,"scale":module._fullkv_softmax_scale})
 assert names
 return {'modules':names,'policy':'full KV in ascending sequence order; local mirrored query partitions','scope':'packed causal BF16 CP prototype; gradients tested against same partitions'}
