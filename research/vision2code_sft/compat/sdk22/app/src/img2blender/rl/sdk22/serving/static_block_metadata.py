"""Pinned fixed-block indices; independent of FLA's small identity LRU.
Only explicitly registered immutable uniform-block metadata uses this path.
All other FLA callers retain their original behavior.
"""
import sys
import torch
from fla.ops.utils import index as index_module
_ORIGINAL=index_module.prepare_chunk_indices
_POOL={};REGISTERED={}

def prepare(cu_seqlens,chunk_size,cu_seqlens_cpu=None):
 entry=REGISTERED.get(id(cu_seqlens))
 if entry is None:return _ORIGINAL(cu_seqlens,chunk_size,cu_seqlens_cpu=cu_seqlens_cpu)
 assert entry['cu'] is cu_seqlens and cu_seqlens_cpu is None
 if chunk_size not in entry['indices']:raise ValueError(f'Unprepared static block chunk size {chunk_size}')
 return entry['indices'][chunk_size]

def install():
 # Native FLA imports the same function into several modules at import time.
 for name,module in list(sys.modules.items()):
  if name.startswith('fla.') and getattr(module,'prepare_chunk_indices',None) is _ORIGINAL:
   setattr(module,'prepare_chunk_indices',prepare)

def fixed_cu(device,batch,block):
 assert not torch.cuda.is_current_stream_capturing()
 key=(str(device),batch,block)
 if key not in _POOL:
  cu=torch.arange(batch+1,device=device,dtype=torch.int32)*block
  indices={}
  for chunk in [16,32,64,128,256]:
   count=(block+chunk-1)//chunk
   indices[chunk]=torch.tensor([[row,col] for row in range(batch) for col in range(count)],device=device,dtype=cu.dtype)
  REGISTERED[id(cu)]={'cu':cu,'indices':indices};_POOL[key]=cu
 install()
 return _POOL[key]
