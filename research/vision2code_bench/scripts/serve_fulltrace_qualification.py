"""Own two isolated TP4 services for context and throughput qualification."""

import argparse
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from svg_agentic_rl.harness.vision2code_harness_v1.config import EvaluationLaunchConfig
from svg_agentic_rl.harness.vision2code_harness_v1.inference_server import (
    server_command,
)
from svg_agentic_rl.runtime.environment import compile_cache_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = json.loads((root / "plan.json").read_text())
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(visible) != 8 or len(plan["profiles"]) != 2:
        raise ValueError("Qualification requires one dedicated eight-GPU node")
    environment = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    environment.update(PYTHONDONTWRITEBYTECODE="1", V2C_REBENCH_ROOT=str(root),
                       SVG_VLLM_MM_PREFIX_REPLAY_WORKAROUND="1")
    template = Path(plan["template_command"])
    configuration = EvaluationLaunchConfig.model_validate_json(
        (template.parents[2] / 'configs/bench_server.json').read_text())
    processes, logs, services = [], [], []

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    opener = build_opener(ProxyHandler({}))
    try:
        for index, profile in enumerate(plan["profiles"]):
            with socket.socket() as handle:
                handle.bind(("0.0.0.0", 0))
                port = handle.getsockname()[1]
            devices = visible[index * 4:(index + 1) * 4]
            _, env = server_command(configuration, run=root, name=profile['name'],
                                    port=port, devices=devices, env=environment)
            command = json.loads(template.read_text())
            command[command.index("--port") + 1] = str(port)
            command[command.index("--max-num-seqs") + 1] = str(profile["max_num_seqs"])
            env.update(CUDA_VISIBLE_DEVICES=','.join(devices), V2C_REPLICA_NAME=profile['name'])
            cache = Path(f"/tmp/svg-compile-{os.environ['SOFY_TASK_ID']}") / 'qualification' / str(index)
            env.update(compile_cache_environment(cache, local_task_id=int(os.environ["SOFY_TASK_ID"])))
            (root / f"command_{index}.json").write_text(json.dumps(command, indent=2) + "\n")
            log = (root / f"model_{index}.log").open("x")
            logs.append(log)
            processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True))
            services.append(dict(profile, port=port, endpoint=f"http://127.0.0.1:{port}/v1/chat/completions"))
        deadline = time.monotonic() + 1800
        ready = set()
        while len(ready) != 2:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("Qualification service exited; inspect its model log")
            if time.monotonic() > deadline:
                raise TimeoutError("Qualification startup exceeded thirty minutes")
            for index, service in enumerate(services):
                if index in ready:
                    continue
                try:
                    with opener.open(service["endpoint"].removesuffix("/chat/completions") + "/models", timeout=3) as response:
                        identity = json.load(response)["data"][0]
                except OSError:
                    continue
                if identity["root"] != plan["weights"] or identity["max_model_len"] != plan["context_tokens"]:
                    raise ValueError("Qualification loaded a different model or context")
                ready.add(index)
            time.sleep(3)
        (root / "ready.json").write_text(json.dumps(dict(host=socket.gethostname(),
            services=services,
            weights=plan["weights"], context_tokens=plan["context_tokens"]), indent=2) + "\n")
        while not (root / "stop.json").exists():
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("Qualification service stopped unexpectedly")
            time.sleep(3)
    finally:
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
