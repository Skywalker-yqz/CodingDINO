"""Graph-safe selected-row capture, diagnostic only; controls must match logits."""
import os; import json; import re
from pathlib import Path
import numpy as np
import torch
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from img2blender.rl.sdk22.serving.alignment_tensor_capture import copy_tensor_rows
from img2blender.rl.sdk22.serving.components import CASE

STATE=None
class State:
 def __init__(self):
  self.ids=torch.full((CASE.prefill,),-1,device='cuda',dtype=torch.int64)
  self.entries={};self.full_entries={};self.full_ids=torch.full_like(self.ids,-1);self.target=None;self.selected=[];self.events=[]
 def add(self,name,width):
  self.entries[name]=torch.full((16,width),float('nan'),dtype=torch.bfloat16,device='cuda')
  return self.entries[name]

def record(x,out):
 assert x.dtype==torch.bfloat16 and x.ndim==2
 copy_tensor_rows(x,STATE.ids,out)

from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

original_load=GPUModelRunner.load_model
def load_model(self,*args,**kwargs):
 global STATE
 result=original_load(self,*args,**kwargs)
 STATE=State()
 global LINEAR_POINTERS
 LINEAR_POINTERS={}
 for pname,ptensor in self.model.named_parameters():
  if '.layers.0.' in pname and any(tag in pname for tag in ('.out_proj.weight','.in_proj_qkvz.weight')):
   label=pname.rsplit('.weight',1)[0]
   LINEAR_POINTERS[ptensor.data_ptr()]=label
   for suffix,width in (('input',ptensor.shape[1]),('output',ptensor.shape[0])):
    STATE.full_entries[label+'.'+suffix]=torch.full((4096,width),float('nan'),device='cuda',dtype=torch.bfloat16)
 global NORM_POINTERS
 NORM_POINTERS={}
 for pname,ptensor in self.model.named_parameters():
  if any(f'.layers.{i}.input_layernorm.weight' in pname for i in (0,1,2,3)):
   label=pname.rsplit('.weight',1)[0]
   NORM_POINTERS[ptensor.data_ptr()]=label
   for suffix in ('combined','normalized'):
    STATE.full_entries[label+'.'+suffix]=torch.full((4096,5120),float('nan'),device='cuda',dtype=torch.bfloat16)
 for name,m in self.model.named_modules():
  if isinstance(m,QwenGatedDeltaNetAttention):
   m._opaque_capture={suffix:STATE.add(name+'.'+suffix,width) for suffix,width in
     [('qkv',m.conv_dim//m.tp_size),('b',m.num_v_heads//m.tp_size),
      ('a',m.num_v_heads//m.tp_size),('core_output',m.value_dim//m.tp_size)]}
  if isinstance(m,QwenGatedDeltaNetAttention) and any(f'.layers.{i}.' in name for i in (0,1,2)):
   m._capture_prefix='' if '.layers.0.' in name else ('layer1.' if '.layers.1.' in name else 'layer2.')
   for suffix,small in m._opaque_capture.items():STATE.full_entries[m._capture_prefix+suffix]=torch.full((110000,small.shape[1]),float('nan'),dtype=torch.bfloat16,device='cuda')
   m._full_capture=True
   for key,width in [('q',512),('k',512),('v',1536),('g',12),('beta',12),('raw_q',512),('raw_k',512)]:
    STATE.full_entries[m._capture_prefix+'precore.'+key]=torch.full((110000,width),float('nan'),dtype=torch.float32 if key=='g' else torch.bfloat16,device='cuda')
  impl=getattr(m,'impl',None)
  if isinstance(impl,FlashAttentionImpl):
   impl._opaque_capture={suffix:STATE.add(name+'.'+suffix,width) for suffix,width in
     [('q',impl.num_heads*impl.head_size),('k',impl.num_kv_heads*impl.head_size),
      ('v',impl.num_kv_heads*impl.head_size),('attention_output',impl.num_heads*impl.head_size)]}
  if isinstance(impl,FlashAttentionImpl) and '.layers.3.' in name:
   for suffix,small in impl._opaque_capture.items():STATE.full_entries['layer3.'+suffix]=torch.full((110000,small.shape[1]),float('nan'),dtype=torch.bfloat16,device='cuda')
   impl._full_capture=True
 assert len(STATE.entries)==256,len(STATE.entries)
 return result
GPUModelRunner.load_model=load_model

original_core=QwenGatedDeltaNetAttention._forward_core
def core(self,mixed_qkv,b,a,core_attn_out):
 points=self._opaque_capture
 for name,x in [('qkv',mixed_qkv),('b',b),('a',a)]:record(x.reshape(x.shape[0],-1),points[name])
 if getattr(self,'_full_capture',False):
  for name,x in [('qkv',mixed_qkv),('b',b),('a',a)]:copy_tensor_rows(x.reshape(x.shape[0],-1),STATE.full_ids,STATE.full_entries[self._capture_prefix+name])
 result=original_core(self,mixed_qkv,b,a,core_attn_out)
 record(core_attn_out.reshape(core_attn_out.shape[0],-1),points['core_output'])
 if getattr(self,'_full_capture',False):copy_tensor_rows(core_attn_out.reshape(core_attn_out.shape[0],-1),STATE.full_ids,STATE.full_entries[self._capture_prefix+'core_output'])
 return result
QwenGatedDeltaNetAttention._forward_core=core
original_attention=FlashAttentionImpl.forward
def attention(self,layer,query,key,value,kv_cache,attn_metadata,output,*args,**kwargs):
 points=self._opaque_capture
 for name,x in [('q',query),('k',key),('v',value)]:record(x.reshape(x.shape[0],-1),points[name])
 if getattr(self,'_full_capture',False):
  for name,x in [('q',query),('k',key),('v',value)]:copy_tensor_rows(x.reshape(x.shape[0],-1),STATE.full_ids,STATE.full_entries['layer3.'+name])
 result=original_attention(self,layer,query,key,value,kv_cache,attn_metadata,output,*args,**kwargs)
 record(output.reshape(output.shape[0],-1),points['attention_output'])
 if getattr(self,'_full_capture',False):copy_tensor_rows(output.reshape(output.shape[0],-1),STATE.full_ids,STATE.full_entries['layer3.attention_output'])
 return result
FlashAttentionImpl.forward=attention

original_prepare=GPUModelRunner._prepare_inputs
def prepare(self,*args,**kwargs):
 result=original_prepare(self,*args,**kwargs)
 if STATE is not None and STATE.target is not None:
  scheduler=args[0] if args else kwargs['scheduler_output']
  ids=np.full(CASE.prefill,-1,dtype=np.int64);full_ids=ids.copy();cursor=0;events=[]
  for request_index,rid in enumerate(self.input_batch.req_ids):
   n=int(scheduler.num_scheduled_tokens.get(rid,0))
   if not n:continue
   assert cursor+n<=CASE.prefill
   if rid==STATE.target or re.fullmatch(re.escape(STATE.target)+r'-[0-9a-f]{8}',rid):
    start=int(self.input_batch.num_computed_tokens_cpu[request_index])
    assert start+n<=110000
    full_ids[cursor:cursor+n]=np.arange(start,start+n)
    for slot,pos in enumerate(STATE.selected):
     if start<=pos<start+n:ids[cursor+pos-start]=slot
    events.append(dict(request=rid,start=start,count=n,row_start=cursor))
   cursor+=n
  assert cursor==scheduler.total_num_scheduled_tokens,(cursor,scheduler.total_num_scheduled_tokens)
  STATE.ids.copy_(torch.from_numpy(ids));STATE.full_ids.copy_(torch.from_numpy(full_ids));STATE.events.extend(events)
 return result
GPUModelRunner._prepare_inputs=prepare

def reset(target,selected):
 assert STATE is not None and len(selected)<=16 and len(set(selected))==len(selected)
 STATE.target=None;STATE.ids.fill_(-1)
 STATE.full_ids.fill_(-1)
 for x in list(STATE.entries.values())+list(STATE.full_entries.values()):x.fill_(float('nan'))
 torch.cuda.synchronize();STATE.selected=selected;STATE.events=[];STATE.target=target
 return dict(enabled=True,points=len(STATE.entries),target=target,selected=selected)
def export(label):
 from vllm.distributed import get_tensor_model_parallel_rank
 torch.cuda.synchronize();rank=get_tensor_model_parallel_rank()
 out=Path(os.environ['PROBE_OUT'])/'traces';out.mkdir(exist_ok=True)
 path=out/f'{label}_rank{rank}.pt'
 coverage={k:int(torch.isfinite(v[:len(STATE.selected)]).all(-1).sum()) for k,v in STATE.entries.items()}
 assert STATE.events and all(n==len(STATE.selected) for n in coverage.values()),('incomplete trace',STATE.target,STATE.events[:2],coverage)
 torch.save(dict(coverage=coverage,target=STATE.target,selected=STATE.selected,events=STATE.events,
                 points={k:v[:len(STATE.selected)].cpu() for k,v in STATE.entries.items()}),path)
 length=max(e['start']+e['count'] for e in STATE.events)
 assert all(torch.isfinite(x[:length]).all() for x in STATE.full_entries.values()),'missing full prefix'
 torch.save(dict(target=STATE.target,length=length,points={k:v[:length].cpu() for k,v in STATE.full_entries.items()}),out/f'{label}_full_boundaries_rank{rank}.pt')
 STATE.target=None;STATE.ids.fill_(-1);STATE.full_ids.fill_(-1)
 return dict(path=str(path),points=len(STATE.entries),events=len(STATE.events))

def record_precore(values):
 from img2blender.rl.sdk22.serving.gdn_contract import ACTIVE
 prefix=ACTIVE._capture_prefix
 for key,x in zip(('q','k','v','g','beta'),values):
  target=STATE.full_entries[prefix+'precore.'+key]
  xx=x.reshape(-1,target.shape[1])
  assert xx.dtype==target.dtype
  copy_tensor_rows(xx,STATE.full_ids,target)


def record_raw_qk(q,k):
 from img2blender.rl.sdk22.serving.gdn_contract import ACTIVE
 prefix=ACTIVE._capture_prefix
 for name,x in [('raw_q',q),('raw_k',k)]:
  dest=STATE.full_entries[prefix+'precore.'+name]
  copy_tensor_rows(x.reshape(-1,dest.shape[1]),STATE.full_ids,dest)

NORM_POINTERS={}
def record_norm_boundary(x,w,y):
 label=NORM_POINTERS.get(w.data_ptr())
 if label is None:return
 for suffix,value in [('combined',x),('normalized',y)]:
  copy_tensor_rows(value.reshape(-1,5120),STATE.full_ids,STATE.full_entries[label+'.'+suffix])

LINEAR_POINTERS={}
def record_linear_boundary(x,w,y):
 label=LINEAR_POINTERS.get(w.data_ptr())
 if label is None:return
 for suffix,value in [('input',x),('output',y)]:
  dst=STATE.full_entries[label+'.'+suffix]
  copy_tensor_rows(value.reshape(-1,dst.shape[1]),STATE.full_ids,dst)
