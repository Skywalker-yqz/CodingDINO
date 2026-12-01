"""Run with torchrun to compare native and CPU-offloaded sparse NLL gradients."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    try:
        from efficient_nll import install, install_cpu_offload, validate
        from logits_offload import install_logits_cpu_offload

        install()
        native = validate(dist.group.WORLD, dist.get_rank(), dist.get_world_size())
        install_logits_cpu_offload()
        install_cpu_offload()
        offloaded = validate(dist.group.WORLD, dist.get_rank(), dist.get_world_size())
        args.output.mkdir(parents=True, exist_ok=True)
        receipt = dict(
            passed=True,
            rank=dist.get_rank(),
            world=dist.get_world_size(),
            native_sparse=native,
            cpu_offloaded_sparse=offloaded,
        )
        (args.output / f"rank_{dist.get_rank():03}.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
