"""Bounded per-request incomplete-block state, reusable under CUDA Graph.
The injected core function must use one common numerical/layout contract.
Request ownership and physical-cache mapping are handled by the scheduler adapter.
"""
import torch
from img2blender.rl.sdk22.serving.static_block_metadata import fixed_cu

class BlockState:
    def __init__(self,capacity,state_example,input_examples,core,block_size=128):
        self.capacity=capacity;self.block=block_size;self.core=core
        self.state=torch.zeros((capacity,*state_example.shape[1:]),device=state_example.device,dtype=state_example.dtype)
        self.tail=[torch.zeros((capacity,block_size,*x.shape[2:]),device=x.device,dtype=x.dtype) for x in input_examples]
        self.count=torch.zeros(capacity,device=state_example.device,dtype=torch.long)
        self.rows=torch.arange(capacity,device=state_example.device)
        self.cu=torch.arange(capacity+1,device=state_example.device,dtype=torch.int32)*block_size
        # Stable tensor identities preserve FLA precomputed index caches across capture.
        self.cu_by_batch={n:fixed_cu(state_example.device,n,block_size) for n in range(1,capacity+1)}

    def reset(self,slot):
        self.state[slot].zero_();self.count[slot]=0
        for x in self.tail:x[slot].zero_()

    def save(self,slot):
        # Includes both committed state and unfinished inputs, never latest-only.
        return (self.state[slot].cpu().clone(),[x[slot].cpu().clone() for x in self.tail],int(self.count[slot].item()))

    def restore(self,slot,snapshot):
        state,tail,count=snapshot
        assert 0<=count<self.block and len(tail)==len(self.tail)
        assert state.shape==self.state[slot].shape
        self.state[slot].copy_(state);self.count[slot]=count
        for dst,src in zip(self.tail,tail):
            assert dst[slot].shape==src.shape
            dst[slot].copy_(src)

    def decode(self,slots,inputs):
        """One token/request, slots are unique including padding slots.
        No CPU synchronization or shape-dependent tensor.item in this path.
        Inputs retain core layout [1,B,...]. Returns [1,B,...] and latest states.
        """
        batch=slots.numel();rows=self.rows[:batch];pos=self.count[slots];values=[]
        for cache,x in zip(self.tail,inputs):
            current=cache[slots];current[rows,pos]=x[0]
            values.append(current.reshape(1,batch*self.block,*current.shape[2:]))
        out,latest=self.core(values,self.state[slots].contiguous(),self.cu_by_batch[batch])
        selected=out.reshape(batch,self.block,*out.shape[2:])[rows,pos].unsqueeze(0)
        commit=pos==self.block-1
        self.state[slots]=torch.where(commit.reshape(batch,*([1]*(self.state.ndim-1))),latest,self.state[slots])
        for cache,val in zip(self.tail,values):
            current=val.reshape(batch,self.block,*cache.shape[2:])
            self.tail_update(cache,slots,current,commit)
        self.count[slots]=(pos+1)%self.block
        return selected,latest

    @staticmethod
    def tail_update(cache,slots,current,commit):
        cache[slots]=torch.where(commit.reshape(len(slots),1,*([1]*(cache.ndim-2))),torch.zeros_like(current),current)

    def prefill(self,slot,inputs):
        """Outside captured decode graph; append a real contiguous input segment.
        Recomputes only an unfinished block, then processes complete new blocks.
        """
        assert not torch.cuda.is_current_stream_capturing()
        old=int(self.count[slot].item());length=inputs[0].shape[1]
        assert length>0 and all(x.shape[1]==length for x in inputs)
        values=[torch.cat((tail[slot:slot+1,:old],x),dim=1).contiguous() for tail,x in zip(self.tail,inputs)]
        total=old+length;full=total//self.block*self.block;outputs=[]
        if full:
            y,committed=self.core([x[:,:full].contiguous() for x in values],self.state[slot:slot+1].contiguous(),None)
            self.state[slot].copy_(committed[0]);outputs.append(y)
        remaining=total-full
        for dst,x in zip(self.tail,values):
            dst[slot].zero_()
            if remaining:dst[slot,:remaining].copy_(x[0,full:])
        self.count[slot]=remaining
        if remaining:
            y,latest=self.core([x[slot:slot+1].contiguous() for x in self.tail],self.state[slot:slot+1].contiguous(),None)
            outputs.append(y[:,:remaining])
        else:latest=self.state[slot:slot+1].clone()
        return torch.cat(outputs,dim=1)[:,old:].contiguous(),latest
