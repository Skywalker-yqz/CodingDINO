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
"""Bounded NCCL and native FA2 probes on every allocated H800 rank."""

import hashlib
import json
import os
import socket
import time
import traceback
from datetime import timedelta
from pathlib import Path


def main():
    import torch
    import torch.distributed as dist
    from flash_attn import flash_attn_varlen_func

    output = Path(os.environ["V2C_GPU_PREFLIGHT_ROOT"])
    output.mkdir(parents=True, exist_ok=True)
    rank, local_rank, world = (
        int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    proof = dict(
        rank=rank,
        local_rank=local_rank,
        world_size=world,
        hostname=socket.gethostname(),
        started=time.time(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        torch=torch.__version__,
    )
    try:
        if world != 128:
            raise ValueError(
                "This preflight requires the complete dedicated 128-GPU allocation"
            )
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        proof["gpu"] = torch.cuda.get_device_name(local_rank)
        if "H800" not in proof["gpu"]:
            raise ValueError("Unexpected GPU model")
        dist.init_process_group(
            "nccl", timeout=timedelta(seconds=180), device_id=device
        )
        proof["nccl"] = list(torch.cuda.nccl.version())
        checks = []
        for size in (1024, 1048576):
            value = torch.full((size,), float(rank + 1), device=device)
            dist.all_reduce(value)
            expected = world * (world + 1) / 2
            if not bool(torch.all(value == expected)):
                raise ValueError("Cross-node NCCL all-reduce returned incorrect values")
            checks.append(dict(elements=size, expected=expected, exact=True))
        proof["nccl_checks"] = checks
        torch.manual_seed(42 + rank)
        length = 262144
        q = torch.randn(
            64, 2, 256, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(
            length, 1, 256, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.randn_like(k, requires_grad=True)
        cuq = torch.tensor([0, 64], device=device, dtype=torch.int32)
        cuk = torch.tensor([0, length], device=device, dtype=torch.int32)
        result = flash_attn_varlen_func(q, k, v, cuq, cuk, 64, length, causal=True)
        gradients = torch.autograd.grad(result.float().square().mean(), (q, k, v))
        if not bool(torch.isfinite(result).all()) or not all(
            bool(torch.isfinite(g).all()) and bool(g.abs().sum() > 0) for g in gradients
        ):
            raise ValueError(
                "Native long-context attention has invalid forward or backward results"
            )
        tail_gradient = float(gradients[2][131072:].abs().sum())
        if not tail_gradient > 0:
            raise ValueError("The attention backward omitted the tail beyond 128K")
        with torch.no_grad():
            altered = v.detach().clone()
            altered[-512:] += 10
            changed = flash_attn_varlen_func(
                q.detach(), k.detach(), altered, cuq, cuk, 64, length, causal=True
            )
            if torch.equal(result, changed):
                raise ValueError("Attention output ignored the final context region")
        torch.cuda.synchronize()
        proof["attention"] = dict(
            backend="native_fa2",
            key_context=length,
            queries=64,
            forward_backward_finite=True,
            tail_gradient=tail_gradient,
            changed_tail_changes_output=True,
        )
        proof["passed"] = True
    except Exception as exc:
        proof.update(passed=False, error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        proof["finished"] = time.time()
        (output / f"rank_{rank:03d}.json").write_text(
            json.dumps(proof, indent=2) + "\n"
        )
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
