"""Exact 128-rank infrastructure test before loading the 64+64 models."""
import json
import os
import socket
import time
from datetime import timedelta
from pathlib import Path
import torch
import torch.distributed as dist

out=Path(os.environ['MINIMAL_COMM_OUT']);out.mkdir(parents=True,exist_ok=True)
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK'])
assert int(os.environ['WORLD_SIZE'])==128 and torch.cuda.device_count()==16
torch.cuda.set_device(local)
assert torch.cuda.get_device_capability()==(8,0)
dist.init_process_group('nccl',timeout=timedelta(seconds=180))
timings=[]
for dtype in (torch.float32,torch.bfloat16):
    value=torch.ones(4*1024*1024,device='cuda',dtype=dtype)
    torch.cuda.synchronize();start=time.monotonic()
    dist.all_reduce(value);torch.cuda.synchronize()
    assert bool((value==128).all()), (rank,str(dtype))
    value.fill_(rank);dist.broadcast(value,src=0)
    assert bool((value==0).all()), (rank,'broadcast')
    timings.append(dict(dtype=str(dtype),seconds=time.monotonic()-start))
(out/f'rank_{rank}.json').write_text(json.dumps(dict(passed=True,rank=rank,host=socket.gethostname(),local_rank=local,timings=timings)))
dist.barrier()
if rank==0:
    rows=[json.loads((out/f'rank_{i}.json').read_text()) for i in range(128)]
    assert all(row['passed'] for row in rows)
    assert len({(row['host'],row['local_rank']) for row in rows})==128
    (out/'result.json').write_text(json.dumps(dict(passed=True,ranks=128,
        scope='FP32/BF16 allreduce and broadcast on exact allocation; no model refit or logprob acceptance'),indent=2))
dist.destroy_process_group()
