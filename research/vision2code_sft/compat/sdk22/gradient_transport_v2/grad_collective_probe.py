"""One-batch TP4 x DP16 gradient-collective reproduction without model loading."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def launch(mode):
    from img2blender.storage import read_json, write_json
    from img2blender.rl.runtime_environment import clean_environment
    from img2blender.rl.sdk22.shared.native_gpu_isolation import acquire
    out = Path(os.environ['BLENDER_RUN_ROOT']) / 'gradient_collectives'
    out.mkdir(parents=True, exist_ok=True)
    locks = acquire(16, out / (socket.gethostname() + '.gpu_locks.json'))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((os.environ['MASTER_ADDR'], 8710)); ip = s.getsockname()[0]
    host = socket.gethostname()
    write_json(out / 'nodes' / (host + '.json'), dict(host=host, ip=ip))
    deadline = time.monotonic() + 180
    while len(list((out / 'nodes').glob('*.json'))) < 4:
        if time.monotonic() > deadline: raise TimeoutError('Four-node registration')
        time.sleep(1)
    nodes = [read_json(p) for p in sorted((out / 'nodes').glob('*.json'))]
    assert len(nodes) == 4
    if host == nodes[0]['host']:
        with socket.socket() as s:
            s.bind(('0.0.0.0', 0)); write_json(out / 'endpoint.json', dict(port=s.getsockname()[1]))
    while not (out / 'endpoint.json').exists(): time.sleep(0.2)
    env, _ = clean_environment(os.environ)
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--nnodes=4', '--nproc-per-node=16',
           '--node-rank=' + str([n['host'] for n in nodes].index(host)),
           '--master-addr=' + nodes[0]['ip'], '--master-port=' + str(read_json(out/'endpoint.json')['port']),
           str(Path(__file__).resolve()), mode, '--worker', '--output', str(out)]
    with (out / (host + '.log')).open('w') as f:
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def worker(mode, out):
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    rank = int(os.environ['RANK']); torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    events=[]
    def event(phase, **extra):
        events.append(dict(phase=phase,time=time.time(),**extra))
        (out/f'events_{rank}.json').write_text(json.dumps(events))
    dist.init_process_group('nccl', timeout=timedelta(seconds=180))
    assert dist.get_world_size() == 64
    for start in range(0, 64, 4):
        g = dist.new_group(list(range(start, start+4)), timeout=timedelta(seconds=180))
        if start <= rank < start+4: tp = g
    for lane in range(4):
        g = dist.new_group(list(range(lane, 64, 4)), timeout=timedelta(seconds=180))
        if rank % 4 == lane: dp = g
    rows = []
    event('groups_created')
    if mode == 'mcore-fixed':
        from safe_gradient_collectives import install
        event('mcore_fix_installed',receipt=install())
    for count in (16*1024*1024, 3362257920):
        x = torch.full((count,), float(rank+1), device='cuda', dtype=torch.float32)
        y = torch.empty((count//16,), device='cuda', dtype=torch.float32)
        norm = torch.ones(339968, device='cuda', dtype=torch.float32)
        torch.cuda.synchronize(); started = time.monotonic()
        event('start_reduce',elements=count)
        if mode == 'mcore-fixed':
            from types import SimpleNamespace
            from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
            bucket=SimpleNamespace(grad_data=x,gradient_scaling_factor=1.0,
                                   params_with_extra_main_grads=[],params_list=[])
            bg=_ParamAndGradBucketGroup.__new__(_ParamAndGradBucketGroup)
            bg.is_first_batch=True;bg.grad_reduce_handle=None;bg.previous_grad_reduce_bucket_group=None
            bg.buckets=[bucket];bg.grad_reduce_finished=False;bg.param_gather_dispatched=False
            bg.cached_grad_buffer_shard_list=[None]
            bg.intra_distributed_optimizer_instance_group=dp
            bg.intra_distributed_optimizer_instance_size=16
            bg.intra_distributed_optimizer_instance_rank=dist.get_rank(dp)
            bg.ddp_config=SimpleNamespace(use_distributed_optimizer=True,num_distributed_optimizer_instances=1,
                overlap_grad_reduce=True,check_for_nan_in_grad=False,check_for_large_grads=False,
                average_in_collective=False,reduce_scatter_with_fp32_accumulation=False)
            bg.start_grad_sync();event('mcore_dispatched',elements=count)
            bg.finish_grad_sync();bg.finish_grad_sync()
            assert bg.grad_reduce_finished and bg.grad_reduce_handle is None
            y=x.chunk(16)[dist.get_rank(dp)]
            from safe_gradient_collectives import phase_fence
            phase_fence();event('host_phase_fence_completed',elements=count)
        elif mode == 'chunk':
            shard = count // 16
            for offset in range(0, shard, 1024*1024):
                length = min(1024*1024, shard-offset)
                packed = torch.cat([x[i*shard+offset:i*shard+offset+length] for i in range(16)])
                dist.reduce_scatter_tensor(y[offset:offset+length], packed, group=dp)
                torch.cuda.synchronize()
        else:
            with dist._coalescing_manager(dp, async_ops=True) as cm:
                dist.reduce_scatter_tensor(y, x, group=dp, async_op=True)
            cm.wait()
            event('coalesced_wait_returned',elements=count)
            if mode == 'fence': torch.cuda.synchronize()
        dp_dispatched = time.monotonic()
        event('before_tp',elements=count)
        dist.all_reduce(norm, group=tp); torch.cuda.synchronize()
        event('after_tp',elements=count)
        expected = sum(i+1 for i in range(rank%4,64,4))
        assert bool((y == expected).all()) and bool((norm == 4).all())
        rows.append(dict(input_elements=count, fp32=True, all_output_elements_correct=True,
                         dp_dispatch_seconds=dp_dispatched-started,
                         total_seconds=time.monotonic()-started))
        del x,y,norm
        torch.cuda.empty_cache()
    (out / f'rank_{rank}.json').write_text(json.dumps(dict(rank=rank, mode=mode, rows=rows)))
    dist.barrier()
    if rank == 0:
        results = [json.loads((out/f'rank_{i}.json').read_text()) for i in range(64)]
        (out/'result.json').write_text(json.dumps(dict(passed=True, ranks=64, mode=mode, results=results)))
        print(json.dumps(dict(passed=True, mode=mode,
            maximum_seconds=max(x['rows'][-1]['total_seconds'] for x in results))), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['baseline','fence','chunk','mcore-fixed'])
    p.add_argument('--worker', action='store_true');p.add_argument('--output',type=Path)
    args=p.parse_args()
    worker(args.mode,args.output) if args.worker else launch(args.mode)
