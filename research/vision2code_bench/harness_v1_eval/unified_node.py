# SPDX-License-Identifier: Apache-2.0
"""Per-node supervisor owning 2x TP4 vLLM replicas, streaming DINOv2+v3 scorer, and unified Harness v1 actor."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import socket
import subprocess
import time
import traceback
from http.client import HTTPException
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from harness_v1_eval.vllm_server import build_vllm_server_command, find_free_port


def verify_thinking_budgets(
    endpoints: list[str], server_cfg: dict, plan: dict, out_path: Path
) -> None:
    """Verify both medium (4096) and xhigh (8192) thinking token budgets on live vLLM endpoints."""
    opener = build_opener(ProxyHandler({}))
    modes = [m for m in plan["modes"] if m["thinking"] and m["thinking_budget_tokens"]]
    if not modes:
        return

    def probe_one(spec: tuple[str, dict]) -> dict:
        endpoint, mode = spec
        budget = int(mode["thinking_budget_tokens"])
        effort = mode["reasoning_effort"]
        payload = {
            "model": server_cfg["served_model_name"],
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": budget + 1024,
            "thinking_token_budget": budget,
            "chat_template_kwargs": {
                "enable_thinking": True,
                "preserve_thinking": True,
                "reasoning_effort": effort,
            },
            "messages": [
                {
                    "role": "user",
                    "content": "Compute 17 * 23 step by step in your reasoning, then output only the integer.",
                }
            ],
        }
        req = Request(
            endpoint,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=300) as resp:
            result = json.load(resp)
        usage = result["usage"]
        reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
        msg = result["choices"][0]["message"]
        if not isinstance(reasoning, int) or not (0 < reasoning <= budget):
            raise ValueError(f"Thinking budget {budget} check failed for {effort}: {reasoning}")
        if not (msg.get("content") or msg.get("tool_calls")):
            raise ValueError(f"Thinking probe for {effort} produced empty answer")
        return {
            "endpoint": endpoint,
            "mode": mode["name"],
            "reasoning_effort": effort,
            "thinking_budget_tokens": budget,
            "observed_reasoning_tokens": reasoning,
            "completion_tokens": usage["completion_tokens"],
        }

    pairs = [(ep, m) for ep in endpoints for m in modes]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(pairs)) as pool:
        checks = list(pool.map(probe_one, pairs))
    out_path.write_text(json.dumps({"passed": True, "checks": checks}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()

    root = args.campaign.resolve()
    plan = json.loads((root / "plan.json").read_text())
    server_cfg = json.loads((root / "server_config.json").read_text())
    frozen_rl = root / "source/RL"

    if server_cfg.get("gdn_export_root"):
        export_receipt = json.loads(
            (Path(server_cfg["gdn_export_root"]) / "export_completed.json").read_text()
        )
        assert (
            export_receipt["checkpoint_step"] == server_cfg["checkpoint_step"]
            and export_receipt["optimizer_updates"] == 0
        )

    rank = int(os.environ.get("SOFY_NODE_RANK", "0"))
    task_id = int(os.environ.get("SOFY_TASK_ID", "0"))
    num_nodes = int(os.environ.get("SOFY_NUM_NODES", str(plan["nodes"])))
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(visible) == 8, f"Expected 8 GPUs per node, got {visible}"

    folder = root / "bench_nodes" / str(rank)
    folder.mkdir(parents=True, exist_ok=True)

    base_env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    media_bin = Path(server_cfg["ffmpeg_bin"])
    base_env["V2C_FFMPEG"] = str(media_bin / "ffmpeg")
    base_env["V2C_FFPROBE"] = str(media_bin / "ffprobe")
    base_env["PATH"] = base_env.get("PATH", "") + os.pathsep + str(media_bin)
    base_env["OMP_NUM_THREADS"] = "4"
    base_env["OPENBLAS_NUM_THREADS"] = "1"

    processes: list[subprocess.Popen] = []
    logs = []
    endpoints: list[str] = []

    def handle_signal(signum: int, _frame) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    began = time.time()
    try:
        # 1. Start 2x TP4 vLLM replicas on GPUs [0..3] and [4..7]
        for idx in range(2):
            devices = visible[idx * 4 : (idx + 1) * 4]
            replica_name = f"rank{rank:02d}_replica{idx}"
            port = find_free_port()
            cmd, child_env = build_vllm_server_command(
                server_cfg,
                eval_root=root,
                replica_name=replica_name,
                replica_index=idx,
                port=port,
                devices=devices,
                base_env=base_env,
                task_id=task_id,
                rl_root=frozen_rl,
            )
            log_file = (folder / f"vllm_{idx}.log").open("w")
            logs.append(log_file)
            processes.append(
                subprocess.Popen(
                    cmd,
                    env=child_env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
            endpoints.append(f"http://127.0.0.1:{port}/v1/chat/completions")

        # 2. Wait for both TP4 vLLM replicas to become healthy
        opener = build_opener(ProxyHandler({}))
        ready: set[int] = set()
        deadline = time.monotonic() + 1800
        while len(ready) < 2:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("A vLLM replica exited during startup; inspect vllm_*.log")
            if time.monotonic() > deadline:
                raise TimeoutError("vLLM startup exceeded 30 minutes")
            for idx, ep in enumerate(endpoints):
                if idx in ready:
                    continue
                try:
                    with opener.open(ep.removesuffix("/chat/completions") + "/models", timeout=3) as r:
                        ident = json.load(r)
                    assert ident["data"][0]["root"] == str(server_cfg["model_weights"])
                    ready.add(idx)
                except (OSError, HTTPException, KeyError, ValueError):
                    continue
            if len(ready) < 2:
                time.sleep(3)

        if server_cfg.get("gdn_export_root"):
            checks = [
                p
                for idx in range(2)
                for p in (root / "inference_weight_checks" / f"rank{rank:02d}_replica{idx}").glob("*.json")
            ]
            assert len(checks) == 8 and all(
                json.loads(p.read_text())["exact_native_gdn_delta"] for p in checks
            ), f"Expected 8 GDN delta checks on rank {rank}, found {len(checks)}"

        if rank == 0:
            verify_thinking_budgets(
                endpoints, server_cfg, plan, folder / "thinking_budget_verified.json"
            )

        (folder / "ready.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "num_nodes": num_nodes,
                    "host": socket.gethostname(),
                    "endpoints": endpoints,
                    "startup_seconds": time.time() - began,
                    "checkpoint_step": server_cfg["checkpoint_step"],
                },
                indent=2,
            )
            + "\n"
        )

        # 3. Start streaming GPU DINOv2-L + DINOv3-L native scorer daemon on cuda:0
        score_done_marker = folder / "actor_done.marker"
        if score_done_marker.exists():
            score_done_marker.unlink()
        scorer_env = dict(base_env)
        scorer_py_paths = [
            str(frozen_rl / "research/vision2code_bench"),
            str(frozen_rl / "research/vision2code_agentic_rl/src"),
            str(
                frozen_rl
                / "research/vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/vendor"
            ),
            str(frozen_rl),
        ]
        scorer_env["PYTHONPATH"] = os.pathsep.join(scorer_py_paths)
        scorer_env["CUDA_VISIBLE_DEVICES"] = visible[0]
        scorer_env["LD_LIBRARY_PATH"] = (
            os.pathsep.join(server_cfg["scoring_library_paths"])
            + os.pathsep
            + scorer_env.get("LD_LIBRARY_PATH", "")
        )
        scorer_cmd = [
            str(server_cfg["scoring_python"]),
            "-u",
            str(frozen_rl / "research/vision2code_bench/harness_v1_eval/score_daemon.py"),
            "--queue-file",
            str(folder / "score_queue.jsonl"),
            "--done-marker",
            str(score_done_marker),
            "--dino-model",
            str(server_cfg["dino_model"]),
            "--dino-preprocessor",
            str(server_cfg["dino_preprocessor"]),
            "--dinov3-model",
            str(server_cfg["dinov3_model"]),
            "--device",
            "cuda:0",
            "--summary-out",
            str(folder / "native_scoring_summary.json"),
        ]
        scorer_log = (folder / "score_daemon.log").open("w")
        logs.append(scorer_log)
        scorer_proc = subprocess.Popen(
            scorer_cmd,
            env=scorer_env,
            stdout=scorer_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        processes.append(scorer_proc)

        # 4. Launch unified multi-mode Vision2Code Harness v1 actor
        actor_env = dict(base_env)
        actor_env["V2C_AGENT_RUNTIME"] = str(server_cfg["agent_runtime"])
        actor_env["V2C_CAIRO_ROOT"] = str(server_cfg["cairo_root"])
        actor_env["PYTHONPATH"] = str(frozen_rl / "research/vision2code_bench")
        agent_sh = frozen_rl / "research/vision2code_agentic_rl/scripts/agent_python.sh"
        actor_cmd = [
            "bash",
            str(agent_sh),
            "-u",
            str(frozen_rl / "research/vision2code_bench/harness_v1_eval/unified_actor.py"),
            "--campaign",
            str(root),
            "--endpoints",
            *endpoints,
        ]
        actor_log = (folder / "actor.log").open("w")
        logs.append(actor_log)
        actor_proc = subprocess.Popen(
            actor_cmd,
            env=actor_env,
            stdout=actor_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        processes.append(actor_proc)

        while actor_proc.poll() is None:
            if any(p.poll() is not None for p in processes[:2]):
                raise RuntimeError("A vLLM replica crashed during evaluation; inspect vllm_*.log")
            if scorer_proc.poll() is not None:
                raise RuntimeError("Native score_daemon exited prematurely; inspect score_daemon.log")
            time.sleep(3)

        assert actor_proc.returncode == 0, f"Actor failed with code {actor_proc.returncode}"
        score_done_marker.write_text("done\n")
        scorer_code = scorer_proc.wait(timeout=900)
        assert scorer_code == 0, f"score_daemon failed with code {scorer_code}"

        (folder / "finished.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "host": socket.gethostname(),
                    "elapsed_seconds": time.time() - began,
                    "status": "complete",
                },
                indent=2,
            )
            + "\n"
        )
    except BaseException as exc:
        (folder / "failed.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "host": socket.gethostname(),
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                    "time": time.time(),
                },
                indent=2,
            )
            + "\n"
        )
        raise
    finally:
        for p in processes:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for p in processes:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
        for lg in logs:
            lg.close()


if __name__ == "__main__":
    main()
