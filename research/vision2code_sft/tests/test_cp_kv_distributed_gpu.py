# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real CP2/TP4 transport equivalence and interleaving stress."""
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from cp_kv_transport import gather_kv


def main():
    from img2blender.rl.sdk22.shared.ordered_row_collectives import ordered_sum, ordered_reduce_scatter
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    rank = dist.get_rank()
    assert dist.get_world_size() == 8
    for base in [0, 4]:
        group = dist.new_group(list(range(base, base+4)), timeout=timedelta(seconds=90))
        if base <= rank < base+4: tp = group
    for base in range(4):
        group = dist.new_group([base, base+4], timeout=timedelta(seconds=90))
        if rank in [base, base+4]: cp = group
    records = []
    for dtype in [torch.float32, torch.bfloat16]:
        for length in [16, 1024, 22928, 32904, 50000, 102400]:
            torch.manual_seed(7100+rank)
            k = torch.randn((length, 2, 128), device="cuda", dtype=dtype)
            v = torch.randn_like(k)
            weights_k = [torch.randn_like(k) for _ in range(2)]
            weights_v = [torch.randn_like(v) for _ in range(2)]
            results = []
            for mode in ["reference", "paired"]:
                x, y = k.detach().clone().requires_grad_(), v.detach().clone().requires_grad_()
                a, b = (all_gather(x, group=cp), all_gather(y, group=cp)) if mode == "reference" else gather_kv(x, y, cp)
                loss = sum((a[r].float()*weights_k[r].float()).sum() + (b[r].float()*weights_v[r].float()).sum() for r in range(2))
                loss.backward(); torch.cuda.synchronize()
                results.append((torch.stack(a).detach(), torch.stack(b).detach(), x.grad.detach(), y.grad.detach()))
            for a, b in zip(*results):
                if not torch.equal(a, b): raise ValueError("CP output or gradient differs")
            records.append(dict(dtype=str(dtype), length=length, forward_bitwise_equal=True, gradient_bitwise_equal=True))
    # Exercise a mesh of overlapping group memberships, not a CP-only test.
    for iteration in range(12):
        x = torch.full((4096, 512), float(rank+1), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        a, b = gather_kv(x[:, None], (x+1)[:, None], cp)
        z = ordered_sum(x.detach(), tp, block_rows=1024)
        q = ordered_reduce_scatter(z, tp, block_rows=1024)
        loss = sum(t.float().sum() for t in (*a, *b)) + q.float().sum()*0
        loss.backward(); torch.cuda.synchronize()
        if not torch.isfinite(x.grad).all(): raise ValueError("Nonfinite interleaving gradient")
    out = Path(os.environ["BLENDER_RUN_ROOT"])/"qualification"
    out.mkdir(exist_ok=True, parents=True)
    (out/f"rank_{rank}.json").write_text(json.dumps(dict(passed=True, rank=rank, cases=records, interleaved_iterations=12), indent=2))
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__": main()
