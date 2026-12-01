# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reuse node-local compiler caches after Ray changes placement-group numbers.

Run only between tasks on the dedicated SFT allocation. Existing directories
and compiler files are never modified. Each physical local rank remains
isolated from the other seven concurrent workers on its node.
"""

import argparse
import json
from pathlib import Path


def seed(root: Path, nodes: int, gpus: int) -> dict:
    if not root.is_absolute() or not root.is_dir() or nodes < 1 or gpus < 1:
        raise ValueError("An existing absolute worker-cache root is required")
    created = {}
    for rank in range(gpus):
        candidates = []
        for path in root.glob(f"lm_policy-*-{rank}"):
            if path.is_symlink() or not path.is_dir():
                continue
            middle = path.name.removeprefix("lm_policy-").rsplit("-", 1)[0]
            if middle.isdigit():
                candidates.append(path)
        if not candidates:
            raise ValueError(f"No existing cache for local GPU {rank}")
        # Most recently used worker directory normally includes the latest
        # qualification's long-context kernels. Compilers validate cache keys.
        source = max(candidates, key=lambda path: path.stat().st_mtime)
        for node in range(nodes):
            alias = root / f"lm_policy-{node}-{rank}"
            if alias.exists() or alias.is_symlink():
                continue
            alias.symlink_to(source.name, target_is_directory=True)
            created[alias.name] = source.name
    return dict(root=str(root), created=created, count=len(created))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--gpus", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(seed(args.root, args.nodes, args.gpus)))


if __name__ == "__main__":
    main()
