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
"""Own an isolated Ray allocation matching the SFT campaign configuration."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def write(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2))
    pending.replace(path)


def launch_control_directory(
    campaign: Path, task: int, resume_step: int | None
) -> Path:
    control = campaign / "launch"
    if resume_step is not None:
        control = control / f"resume_task_{task}"
    return control


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--resume-step", type=int)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--target-steps", type=int)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument(
        "--runtime-id",
        type=int,
        help="Isolate an owned diagnostic Ray runtime within an existing allocation",
    )
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    config = json.loads((campaign / "configs/sft.json").read_text())
    nodes_expected = config["cluster"]["num_nodes"]
    gpus_per_node = config["cluster"]["gpus_per_node"]
    rank, task = int(os.environ["NODE_RANK"]), int(os.environ["JOB_ID"])
    runtime_id = (
        int.from_bytes(
            hashlib.sha256(f"{campaign}:{task}".encode()).digest()[:4], "big"
        )
        or 1
        if args.runtime_id is None
        else args.runtime_id
    )
    if runtime_id <= 0:
        raise ValueError("Runtime identifier must be positive")
    assert int(os.environ["NNODES"]) == nodes_expected
    assert len(set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))) == gpus_per_node
    control = launch_control_directory(campaign, task, args.resume_step)
    folder = control / f"node_{rank}"
    folder.mkdir(parents=True, exist_ok=False)
    performance = config.get("fulltrace_performance", {})
    namespace = performance.get("startup_cache_namespace")
    cache_id = runtime_id
    if namespace:
        # Local caches survive resume; Ray sockets and task control remain isolated.
        cache_key = f"{namespace}:{sys.version}:{Path(__file__).parent.resolve()}"
        cache_id = (
            int.from_bytes(hashlib.sha256(cache_key.encode()).digest()[:4], "big") or 1
        )
    cache = Path(f"/tmp/v2c-compile-{cache_id}")
    cache.mkdir(exist_ok=bool(namespace))
    sockets = Path(f"/tmp/sft-ray-{runtime_id}-{rank}")
    sockets.mkdir(exist_ok=False)
    from vision2code_agentic_rl.runtime.environment import compile_cache_environment

    os.environ.update(
        compile_cache_environment(cache / "supervisor", local_task_id=cache_id)
    )
    os.environ.update(
        NRL_COMPILE_CACHE_ROOT=str(cache / "workers"),
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        RAY_USAGE_STATS_ENABLED="0",
        RAY_ENABLE_UV_RUN_RUNTIME_ENV="0",
        PYTHONDONTWRITEBYTECODE="1",
        V2C_SFT_PIXEL_CACHE=f"/tmp/v2c-sft-pixels-{runtime_id}",
    )
    import ray
    from ray._private.node import Node
    from ray._private.parameter import RayParams
    from ray._private.services import get_node_ip_address

    ip = get_node_ip_address(os.environ["MASTER_ADDR"] + ":8710")
    address = None
    node = driver = None

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    try:
        if rank:
            deadline = time.monotonic() + 600
            while not (control / "head_ready.json").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("Ray head did not start")
                time.sleep(2)
            address = json.loads((control / "head_ready.json").read_text())["address"]
        params = RayParams(
            gcs_address=address,
            gcs_server_port=None if rank else 0,
            node_ip_address=ip,
            node_name=os.environ["NODE_ID"],
            num_cpus=32,
            num_gpus=gpus_per_node,
            resources={f"v2c_job_{runtime_id}": 1, "worker_units": gpus_per_node},
            object_store_memory=(8 if performance.get("local_vision") else 128)
            * 1024**3,
            plasma_directory="/dev/shm",
            object_spilling_directory=str(cache / "spill"),
            temp_dir=str(folder / "ray"),
            raylet_socket_name=str(sockets / "raylet"),
            plasma_store_socket_name=str(sockets / "plasma"),
            include_dashboard=False if rank == 0 else None,
            min_worker_port=28016,
            max_worker_port=28127,
            node_manager_port=0,
            object_manager_port=0,
            runtime_env_agent_port=0,
            dashboard_agent_listen_port=0,
            metrics_agent_port=0,
            metrics_export_port=0,
        )
        node = Node(params, head=rank == 0, shutdown_at_exit=True, spawn_reaper=True)
        write(
            folder / "ready.json",
            {
                "task_id": task,
                "runtime_id": runtime_id,
                "rank": rank,
                "node": os.environ["NODE_ID"],
                "address": node.gcs_address,
            },
        )
        if rank == 0:
            address = node.gcs_address
            write(control / "head_ready.json", {"address": address, "task_id": task})
            ray.init(address=address, log_to_driver=False)
            deadline = time.monotonic() + 900
            while len([n for n in ray.nodes() if n["Alive"]]) < nodes_expected:
                if time.monotonic() > deadline:
                    raise TimeoutError("Ray workers did not join")
                time.sleep(2)
            ray.shutdown()
            with (folder / "driver.log").open("x") as log:
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).with_name("gpu_driver.py")),
                    "--campaign",
                    str(campaign),
                    "--ray-address",
                    address,
                ]
                if args.resume_step is not None:
                    command.extend(["--resume-step", str(args.resume_step)])
                if args.stop_after is not None:
                    command.extend(["--stop-after", str(args.stop_after)])
                if args.target_steps is not None:
                    command.extend(["--target-steps", str(args.target_steps)])
                if args.export_only:
                    command.append("--export-only")
                driver = subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            code = driver.wait()
            terminal = (campaign / "sft_completed.json").exists() or (
                args.stop_after is not None
                and (campaign / "paused_checkpoint.json").exists()
            )
            if code or not terminal:
                raise RuntimeError(
                    f"SFT driver exited {code}; inspect {folder / 'driver.log'}"
                )
            write(control / "finished.json", {"time": time.time(), "task_id": task})
        else:
            while not (control / "finished.json").exists():
                if list(control.glob("node_*/failed.json")):
                    raise RuntimeError("Another SFT node failed")
                time.sleep(5)
    except BaseException as error:
        write(folder / "failed.json", {"time": time.time(), "error": repr(error)})
        raise
    finally:
        if driver is not None and driver.poll() is None:
            os.killpg(driver.pid, signal.SIGTERM)
            try:
                driver.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(driver.pid, signal.SIGKILL)
        ray.shutdown()
        if node is not None:
            node.kill_all_processes(check_alive=False, allow_graceful=True)


if __name__ == "__main__":
    main()
