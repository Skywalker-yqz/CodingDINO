# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Own the multi-node Ray cluster and node-local Vision2Code Harness v1 sandboxes."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _find_verified_local_root(source_str: str) -> str | None:
    origin = Path(source_str)
    fingerprint = hashlib.sha256((origin / "manifest.json").read_bytes()).hexdigest()
    identity = hashlib.sha256(
        (str(origin.resolve()) + fingerprint).encode()
        + (
            (origin / "render_policy.json").read_bytes()
            if (origin / "render_policy.json").exists()
            else b""
        )
    ).hexdigest()[:16]
    candidates: list[Path] = []
    for pattern in ("v2c-*", "vision2code-rl-*", "official-video-*"):
        for parent in sorted(Path("/tmp").glob(pattern)):
            candidates.append(parent / identity)
            candidates.append(parent / "runtime" / identity)
    for candidate in candidates:
        ready = candidate / "READY.json"
        if ready.is_file() and (candidate / "rootfs/dev/null").exists():
            try:
                if json.loads(ready.read_text()).get("source_manifest_sha256") == fingerprint:
                    return str(candidate)
            except Exception:
                continue
    return None


def stage_harness(campaign: Path, task: int, node_id: str, folder: Path) -> None:
    """Validate reusable roots or stage fresh CPU jails in /tmp before Gym starts."""
    config = json.loads((campaign / "configs/harness.json").read_text())
    settings = json.loads((campaign / "configs/rl.json").read_text())["vision2code_rl"]
    local = Path(f"/tmp/vision2code-rl-{task}")
    local.mkdir(exist_ok=True)

    sources = {str(config["shell_base"])}
    for profile in config["runtime_profiles"].values():
        sources.update(str(profile[k]) for k in ("base", "render_base") if k in profile)

    mapping: dict[str, str] = {}
    if settings["runtime_reuse_manifest"] is not None:
        candidates = json.loads(Path(settings["runtime_reuse_manifest"]).read_text())
        reuse_map = candidates.get(node_id) or {}
        for source_str, destination_str in reuse_map.items():
            source, destination = Path(source_str), Path(destination_str)
            if (
                destination.is_relative_to("/tmp")
                and (destination / "READY.json").is_file()
                and (destination / "rootfs/dev/null").exists()
                and hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()
                == hashlib.sha256((destination / "manifest.json").read_bytes()).hexdigest()
            ):
                mapping[source_str] = destination_str

    missing: set[str] = set()
    for src in sorted(sources):
        if src in mapping:
            continue
        found = _find_verified_local_root(src)
        if found is not None:
            mapping[src] = found
        else:
            missing.add(src)

    if missing:
        from vision2code_agentic_rl.harness.vision2code_harness_v1.runtime import (
            prepare,
        )

        lock_f = Path("/tmp/vision2code-rl-shared.lock").open("w")
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            minimal_profiles = {f"src_{i}": {"base": s} for i, s in enumerate(sorted(missing))}
            first_missing = sorted(missing)[0]
            minimal_cfg = folder / "runtime_missing_sources.json"
            minimal_cfg.write_text(
                json.dumps({"shell_base": first_missing, "runtime_profiles": minimal_profiles}) + "\n"
            )
            prepare(minimal_cfg, local / "runtime", folder / "runtime_staged.json")
            staged_map = json.loads((folder / "runtime_staged.json").read_text())["mapping"]
            mapping.update(staged_map)
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            lock_f.close()

    config["shell_base"] = mapping[config["shell_base"]]
    for profile in config["runtime_profiles"].values():
        for key in ["base", "render_base"]:
            if key in profile:
                profile[key] = mapping[profile[key]]
    write(
        folder / "runtime.json",
        {"mapping": mapping, "reused_count": len(sources) - len(missing)},
    )
    write(local / "harness.json", config)
    assert (
        config["harness_version"] == "vision2code_harness_v1"
        and config["context_tokens"] == settings["context_tokens"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    config = json.loads((campaign / "configs/rl.json").read_text())
    ffmpeg_bin = Path(config["vision2code_rl"]["ffmpeg_bin"])
    os.environ.update(V2C_FFMPEG=str(ffmpeg_bin / "ffmpeg"), V2C_FFPROBE=str(ffmpeg_bin / "ffprobe"))
    os.environ["PATH"] += os.pathsep + str(ffmpeg_bin)
    rank = int(
        os.environ.get("NODE_RANK")
        or os.environ.get("SOFY_NODE_RANK")
        or os.environ.get("RANK", "0")
    )
    task = int(
        os.environ.get("JOB_ID")
        or os.environ.get("SOFY_TASK_ID")
        or os.environ.get("TORCHELASTIC_RUN_ID", "0")
    )
    expected_nodes = config["cluster"]["num_nodes"]
    expected_gpus = config["cluster"]["gpus_per_node"]
    nnodes_env = os.environ.get("NNODES") or os.environ.get("SOFY_NUM_NODES")
    if nnodes_env is not None:
        assert expected_nodes == int(nnodes_env)
    os.environ["NODE_RANK"] = str(rank)
    os.environ["JOB_ID"] = str(task)
    os.environ["NNODES"] = str(expected_nodes)
    if "MASTER_ADDR" not in os.environ and "SOFY_MASTER_ADDR" in os.environ:
        os.environ["MASTER_ADDR"] = os.environ["SOFY_MASTER_ADDR"]
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        assert len(set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))) == expected_gpus
    control = campaign / "launch"
    folder = control / f"node_{rank}"
    folder.mkdir(parents=True, exist_ok=False)
    cache = Path(f"/tmp/v2c-compile-{task}")
    cache.mkdir(exist_ok=False)
    sockets = Path(f"/tmp/vision2code-rl-ray-{task}-{rank}")
    sockets.mkdir(exist_ok=False)

    from vision2code_agentic_rl.paths import dependency_root
    from vision2code_agentic_rl.runtime.environment import compile_cache_environment

    os.environ.update(compile_cache_environment(cache / "supervisor", local_task_id=task))
    dependencies = str(dependency_root())
    os.environ.update(
        PYTHONFAULTHANDLER="1",
        PYTHONUNBUFFERED="1",
        NRL_COMPILE_CACHE_ROOT=str(cache / "workers"),
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        RAY_USAGE_STATS_ENABLED="0",
        RAY_ENABLE_UV_RUN_RUNTIME_ENV="0",
        PYTHONDONTWRITEBYTECODE="1",
        HF_DATASETS_CACHE=str(campaign / "hf_datasets_cache"),
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_GDN_DECODE_KERNEL="triton",
        V2C_RL_DEPENDENCIES=dependencies,
        SVG_RL_DEPENDENCIES=dependencies,
        V2C_TASK_STORAGE_ROOT=str(campaign),
        SVG_TASK_STORAGE_ROOT=str(campaign),
    )
    node_id = os.environ.get("NODE_ID") or os.uname().nodename
    stage_harness(campaign, task, node_id, folder)

    master = os.environ.get("MASTER_ADDR", "127.0.0.1")
    ray_port = 6380 + (task % 1000)
    ray_address = f"{master}:{ray_port}"
    object_store_bytes = str(128 * 1024**3)
    ray_bin = str(Path(sys.executable).parent / "ray")
    ray_cmd = [
        ray_bin,
        "start",
        "--block",
        f"--temp-dir={sockets}",
        f"--object-store-memory={object_store_bytes}",
        f"--num-gpus={expected_gpus}",
    ]
    if rank == 0:
        ray_cmd.extend(["--head", f"--port={ray_port}"])
        write(control / "head.json", {"address": ray_address, "task_id": task})
    else:
        head_file = control / "head.json"
        deadline = time.monotonic() + 300
        while not head_file.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for Ray head registration")
            time.sleep(1)
        ray_address = json.loads(head_file.read_text())["address"]
        ray_cmd.append(f"--address={ray_address}")

    ray_proc = subprocess.Popen(ray_cmd)
    write(folder / "ready.json", {"rank": rank, "node_id": node_id, "time": time.time()})
    try:
        if rank == 0:
            deadline = time.monotonic() + 600
            while any(
                not (control / f"node_{r}/ready.json").is_file()
                for r in range(expected_nodes)
            ):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Not all worker nodes staged their harness")
                time.sleep(1)
            driver_cmd = [
                sys.executable,
                "-u",
                "-m",
                "vision2code_agentic_rl.training.rl_driver",
                "--campaign",
                str(campaign),
                "--ray-address",
                ray_address,
            ]
            code = subprocess.call(driver_cmd)
            write(control / "driver_exit.json", {"exit_code": code, "time": time.time()})
            if code != 0:
                sys.exit(code)
        else:
            exit_file = control / "driver_exit.json"
            while not exit_file.is_file():
                if ray_proc.poll() is not None:
                    sys.exit(ray_proc.returncode or 1)
                time.sleep(2)
            code = json.loads(exit_file.read_text())["exit_code"]
            if code != 0:
                sys.exit(code)
    finally:
        if ray_proc.poll() is None:
            ray_proc.send_signal(signal.SIGTERM)
            try:
                ray_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                ray_proc.kill()
        subprocess.run([ray_bin, "stop", "--force"], check=False)


if __name__ == "__main__":
    main()
