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

"""Real 128-PPU admission test: DP+CP groups, native aliases and bounded gathers."""
from datetime import timedelta
import argparse,json,os,socket,time
from pathlib import Path


def main():
    import torch
    import torch.distributed as dist
    from param_gather_transport import bounded_gather
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--mode');a=p.parse_args()
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==128
    torch.cuda.set_device(local);dist.init_process_group('nccl',timeout=timedelta(seconds=90))
    a.output.mkdir(parents=True,exist_ok=True);events=[]
    for pp in range(2):
        for tp in range(4):
            members=[16*n+8*pp+4*cp+tp for n in range(8)for cp in range(2)]
            g=dist.new_group(members,timeout=timedelta(seconds=90))
            if rank in members:group=g;members_here=members
    gr=dist.get_rank(group);world=dist.get_world_size(group)
    os.environ['V2C_MTP_TEST_DEVICE']='cuda'
    from test_mtp_distributed import main as validate_mtp_math
    validate_mtp_math()
    from test_te_sp_transport import main as validate_te_sp
    validate_te_sp()
    # Actual first-step watchdog payload, and larger checkpoint payload.
    for count in (3203856,22282240):
        output=torch.zeros((world,count),device='cuda',dtype=torch.bfloat16)
        local_data=output[gr];local_data.fill_(gr+1)
        torch.cuda.synchronize();start=time.monotonic()
        bounded_gather(output.reshape(-1),local_data,group=group)
        seconds=time.monotonic()-start
        assert all(bool((output[r]==r+1).all())for r in range(world))
        events.append(dict(kind='aliased_DP_CP16_bounded_param_gather',local_bytes=count*2,seconds=seconds,byte_exact=True))
        (a.output/f'rank_{rank}_progress.json').write_text(json.dumps(events))
        if seconds>30:raise RuntimeError('Parameter gather transport too slow for full training admission: '+str(seconds))
        del output,local_data
    # Multiple sequential buckets, matching the distributed optimizer call shape.
    for k in range(3):
        count=3203856+k*16
        output=torch.full((world,count),-1,device='cuda',dtype=torch.bfloat16);local_data=output[gr];local_data.fill_(gr+k)
        start=time.monotonic();bounded_gather(output.reshape(-1),local_data,group=group)
        assert all(bool((output[r]==r+k).all())for r in range(world))
        events.append(dict(kind='sequential_parameter_bucket',bucket=k,seconds=time.monotonic()-start,byte_exact=True))
    # Subsequent model-parallel control reduction must also complete.
    control=torch.tensor([1],device='cuda',dtype=torch.int32);dist.all_reduce(control,op=dist.ReduceOp.MIN);torch.cuda.synchronize();assert int(control)==1
    report=dict(passed=True,rank=rank,host=socket.gethostname(),members=members_here,events=events,
        environment={k:os.environ.get(k)for k in ['NCCL_IB_DISABLE','NCCL_NET','NCCL_SOCKET_IFNAME','NCCL_NTHREADS','NCCL_NET_GDR_LEVEL','NCCL_IB_PCI_RELAXED_ORDERING']})
    (a.output/f'rank_{rank}.json').write_text(json.dumps(report,indent=2));dist.barrier()
    if rank==0:
        reports=[json.loads((a.output/f'rank_{i}.json').read_text())for i in range(128)]
        (a.output/'result.json').write_text(json.dumps(dict(passed=True,ranks=128,results=reports),indent=2))
    dist.destroy_process_group()


if __name__=='__main__':main()
