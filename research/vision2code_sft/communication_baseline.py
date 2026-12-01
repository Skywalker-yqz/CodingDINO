# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exact-allocation 128GPU preflight and bounded bandwidth measurements."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import time


def main():
    import torch
    import torch.distributed as dist
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['sft','comm','learner'],required=True);a=p.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    assert world==128 and torch.cuda.device_count()==16
    torch.cuda.set_device(local);dist.init_process_group('nccl',timeout=timedelta(seconds=180))
    a.output.mkdir(parents=True,exist_ok=True);rows=[]
    for dtype in (torch.float32,torch.bfloat16):
        x=torch.ones(4*1024*1024,device='cuda',dtype=dtype)
        torch.cuda.synchronize();started=time.monotonic();dist.all_reduce(x);torch.cuda.synchronize()
        assert bool((x==world).all())
        x.fill_(rank);dist.broadcast(x,src=0);assert bool((x==0).all())
        rows.append(dict(operation='all128_allreduce_broadcast',dtype=str(dtype),seconds=time.monotonic()-started))
    if a.mode=='sft':
        # Physical node-local TP4 CP2 PP2 mapping: checkpoint exchange uses
        # both CP peers and all eight DP nodes, sixteen ranks/group. A world-only
        # allreduce did not cover the failing subgroup/large-tensor path.
        for pp in range(2):
            for tp in range(4):
                members=[16*n+8*pp+4*cp+tp for n in range(8) for cp in range(2)]
                group=dist.new_group(members,timeout=timedelta(seconds=180))
                if rank in members:load_group=group;load_members=members
        for count in (2621440,22282240):
            x=torch.full((count,),float(dist.get_rank(load_group)),device='cuda',dtype=torch.bfloat16)
            y=torch.empty(count*16,device='cuda',dtype=torch.bfloat16)
            torch.cuda.synchronize();started=time.monotonic()
            dist.all_gather_into_tensor(y,x,group=load_group);torch.cuda.synchronize()
            assert all(bool((y[n*count:(n+1)*count]==n).all()) for n in range(16))
            rows.append(dict(operation='checkpoint_DP_CP16_gather',members=load_members,
                local_bytes=x.numel()*x.element_size(),seconds=time.monotonic()-started))
            del x,y
    if a.mode=='comm':
        # TP4×PP2×CP2 occupies each complete node; DP8 spans the nodes.
        for lane in range(16):
            members=[lane+16*n for n in range(8)]
            group=dist.new_group(members,timeout=timedelta(seconds=180))
            if rank in members:dp=group
        for count in (1024*1024,16*1024*1024,64*1024*1024):
            x=torch.full((count,),float(dist.get_rank(dp)),device='cuda',dtype=torch.bfloat16)
            y=torch.empty(count*8,device='cuda',dtype=torch.bfloat16)
            times=[]
            for _ in range(3):
                torch.cuda.synchronize();started=time.monotonic()
                dist.all_gather_into_tensor(y,x,group=dp);torch.cuda.synchronize()
                times.append(time.monotonic()-started)
            assert all(bool((y[n*count:(n+1)*count]==n).all()) for n in range(8))
            rows.append(dict(operation='actual_DP8_parameter_allgather',local_bytes=x.numel()*x.element_size(),
                output_bytes=y.numel()*y.element_size(),seconds=times))
            del x,y
    report=dict(passed=True,rank=rank,host=socket.gethostname(),local_rank=local,rows=rows,
                nccl_config={k:os.environ.get(k) for k in ('NCCL_NTHREADS','NCCL_MIN_NCHANNELS','NCCL_MAX_NCHANNELS','NCCL_PROTO','NCCL_ALGO')})
    (a.output/f'rank_{rank}.json').write_text(json.dumps(report,indent=2))
    dist.barrier()
    if rank==0:
        values=[json.loads((a.output/f'rank_{r}.json').read_text()) for r in range(world)]
        assert len({(x['host'],x['local_rank']) for x in values})==128
        (a.output/'result.json').write_text(json.dumps(dict(passed=True,ranks=128,mode=a.mode,results=values,
            scope='communication only; no model/logprob or full-step speedup claim'),indent=2))
    dist.destroy_process_group()


if __name__=='__main__':main()
