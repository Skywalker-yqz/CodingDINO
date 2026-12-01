"""Real TP4 qualification, including the payload of the failed TE collective."""
from datetime import timedelta
from pathlib import Path
import json,os,time
import torch
import torch.distributed as dist
import te_sp_transport


def main():
    local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
    external_group=dist.is_initialized()
    if not external_group:dist.init_process_group('nccl',timeout=timedelta(seconds=90))
    rank=dist.get_rank();world=dist.get_world_size();assert world%4==0
    for base in range(0,world,4):
        group=dist.new_group(list(range(base,base+4)),timeout=timedelta(seconds=90))
        if base<=rank<base+4:mine=group
    contract=te_sp_transport.install()
    from transformer_engine.pytorch.module import layernorm_linear
    results=[]
    # Same 25,149,440 input elements as the failed all-gather; then a different
    # length and repeated calls, exercising allocations/reuse across steps.
    for count in [25149440,25149440+512,1048576,25149440]:
        x=torch.full((count//512,512),float(dist.get_rank(mine)+1),device='cuda',dtype=torch.bfloat16)
        started=time.monotonic()
        y,work=layernorm_linear.gather_along_first_dim(x,mine,async_op=True)
        assert work is None
        view=y.view(4,-1)
        assert all(bool((view[r]==r+1).all())for r in range(4))
        elapsed=time.monotonic()-started
        assert elapsed<45,elapsed
        results.append(dict(input_elements=count,seconds=elapsed,byte_exact=True))
        del x,y,view
    # Dense BF16 TE forward/backward equality against the original transport.
    import transformer_engine.pytorch as te
    from unittest.mock import patch
    original=te_sp_transport.gather.__wrapped__
    torch.manual_seed(912)
    model=te.LayerNormLinear(512,1024,eps=1e-6,tp_group=mine,tp_size=4,
        sequence_parallel=True,parallel_mode='column',params_dtype=torch.bfloat16,
        device='cuda',bias=False)
    x=torch.randn((32,1,512),device='cuda',dtype=torch.bfloat16,requires_grad=True)
    torch.manual_seed(713)
    model(x).float().square().mean().backward()
    reference=[x.grad.clone()]+[p.grad.clone()for p in model.parameters()]
    model.zero_grad(set_to_none=True);x.grad=None
    with patch.object(layernorm_linear,'gather_along_first_dim',original):
        model(x).float().square().mean().backward()
    actual=[x.grad]+[p.grad for p in model.parameters()]
    for a,b in zip(reference,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)
    out=Path(os.environ['PROBE_OUT'])/'te_sp_golden';out.mkdir(exist_ok=True,parents=True)
    (out/f'rank_{rank}.json').write_text(json.dumps(dict(passed=True,rank=rank,contract=contract,
        results=results,te_gradient_byte_exact=True),indent=2))
    dist.barrier()
    if rank==0:print('TE_SP_GOLDEN_PASSED',world,flush=True)
    if not external_group:dist.destroy_process_group()


if __name__=='__main__':main()
