# SPDX-License-Identifier: Apache-2.0
"""Dynamic 256-GPU official 6-benchmark shard scheduler across multiple modes simultaneously."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def build_official_jobs(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Build LPT-ordered official GPU scoring shards across all modes (3d -> video -> cc_hard -> vfig)."""
    jobs: list[dict[str, Any]] = []
    # Tier 0: 3DHarnessBench aggregate jobs (1 per mode, internal 24-way Blender parallelism)
    for m in plan["modes"]:
        jobs.append(
            {
                "job_id": f"{m['name']}__3dharnessbench__0_of_1",
                "mode_name": m["name"],
                "model_id": m["model_id"],
                "run_dir": m["run_dir"],
                "benchmark": "3dharnessbench",
                "shard": 0,
                "world_size": 1,
                "tier": 0,
            }
        )
    # Tier 1: Video shards (128 shards per mode -> ~5.4 samples/shard so 256 GPUs finish together)
    for shard in range(128):
        for m in plan["modes"]:
            jobs.append(
                {
                    "job_id": f"{m['name']}__video__{shard:03d}_of_128",
                    "mode_name": m["name"],
                    "model_id": m["model_id"],
                    "run_dir": m["run_dir"],
                    "benchmark": "video",
                    "shard": shard,
                    "world_size": 128,
                    "tier": 1,
                }
            )
    # Tier 2: CC-HARD shards (16 shards per mode)
    for shard in range(16):
        for m in plan["modes"]:
            jobs.append(
                {
                    "job_id": f"{m['name']}__cc_hard__{shard:02d}_of_16",
                    "mode_name": m["name"],
                    "model_id": m["model_id"],
                    "run_dir": m["run_dir"],
                    "benchmark": "cc_hard",
                    "shard": shard,
                    "world_size": 16,
                    "tier": 2,
                }
            )
    # Tier 3: VFIG shards (16 shards per mode)
    for shard in range(16):
        for m in plan["modes"]:
            jobs.append(
                {
                    "job_id": f"{m['name']}__vfig__{shard:02d}_of_16",
                    "mode_name": m["name"],
                    "model_id": m["model_id"],
                    "run_dir": m["run_dir"],
                    "benchmark": "vfig",
                    "shard": shard,
                    "world_size": 16,
                    "tier": 3,
                }
            )
    return jobs


def export_all_submissions(plan: dict[str, Any], bench_root: Path, official_cfg: dict[str, Any]) -> None:
    agent_py = Path(official_cfg["agent_runtime"]) / "agent_venv/bin/python"
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for m in plan["modes"]:
        run_dir = Path(m["run_dir"])
        marker = run_dir / "official_export_completed.json"
        if marker.is_file():
            continue
        cmd = [
            os.environ.get("V2C_UV_BIN") or "uv",
            "run",
            "--no-project",
            "--offline",
            "--python",
            str(agent_py),
            "python",
            str(bench_root / "adapters/export_submissions.py"),
            "--run",
            str(run_dir),
            "--output",
            str(run_dir / "official_submissions"),
        ]
        subprocess.run(cmd, env=env, check=True, timeout=600)
        write_json(marker, {"exported": True, "time": time.time()})


def start_drawai_rules(plan: dict[str, Any], bench_root: Path, official_cfg: dict[str, Any]) -> list[tuple[str, subprocess.Popen, Any]]:
    procs = []
    drawai_dataset = Path(official_cfg["data_root"]) / "vision2code/img_to_svg/drawai_bench/raw"
    drawai_repo = Path(official_cfg["repos"]) / "DrawAI"
    browser_wrapper = bench_root / "scripts/drawai_chromium.sh"
    chromium_candidates = [
        Path(os.environ.get("DRAWAI_CHROMIUM_REAL", "")),
        Path.home() / ".cache/ms-playwright/chromium-1248/chrome-linux64/chrome",
        *sorted((Path(official_cfg["runtime_root"]) / "ms-playwright").glob("chromium-*/chrome-linux64/chrome")),
    ]
    chromium = next((str(c) for c in chromium_candidates if c.is_file()), "")
    agent_py = Path(official_cfg["agent_runtime"]) / "agent_venv/bin/python"

    for m in plan["modes"]:
        run_dir = Path(m["run_dir"])
        out_dir = run_dir / "official_drawai_rules"
        summary = out_dir / "summary.json"
        if summary.is_file() and json.loads(summary.read_text()).get("complete"):
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            os.environ.get("V2C_UV_BIN") or "uv",
            "run",
            "--no-project",
            "--offline",
            "--python",
            str(agent_py),
            "python",
            str(bench_root / "adapters/score_drawai.py"),
            "--index",
            str(run_dir / "official_submissions/index.json"),
            "--output",
            str(out_dir),
            "--model",
            m["model_id"],
            "--dataset",
            str(drawai_dataset),
            "--repo",
            str(drawai_repo),
            "--browser",
            str(browser_wrapper),
            "--rule-only",
            "--rule-concurrency",
            "32",
        ]
        env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["LD_LIBRARY_PATH"] = ":".join(
            [
                str(Path(official_cfg["runtime_root"]) / "browser_libs"),
                str(Path(official_cfg["cairo"]) / "lib"),
                env.get("LD_LIBRARY_PATH", ""),
            ]
        ).strip(":")
        env["FONTCONFIG_FILE"] = str(Path(official_cfg["cairo"]) / "fonts.conf")
        env["FONTCONFIG_PATH"] = str(official_cfg["cairo"])
        if chromium:
            env["DRAWAI_CHROMIUM_REAL"] = chromium
        log = (out_dir / "launcher.log").open("a")
        proc = subprocess.Popen(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        procs.append((m["name"], proc, log))
    return procs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()

    root = args.campaign.resolve()
    plan = json.loads((root / "plan.json").read_text())
    official_cfg_path = root / "official_config.json"
    official_cfg = json.loads(official_cfg_path.read_text())
    bench_root = root / "source/RL/research/vision2code_bench"
    worker_script = bench_root / "scripts/score_worker.py"
    agent_py = Path(official_cfg["agent_runtime"]) / "agent_venv/bin/python"

    rank = int(os.environ.get("SOFY_NODE_RANK", "0"))
    task_id = os.environ.get("SOFY_TASK_ID", "0")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")

    claims_root = root / "official_score_claims"
    claims_root.mkdir(parents=True, exist_ok=True)
    node_dir = root / "official_score_nodes" / f"task_{task_id}" / f"node_{rank}"
    node_dir.mkdir(parents=True, exist_ok=True)

    def handle_sig(signum: int, _frame) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    export_marker = root / "official_exports_ready.json"
    drawai_procs: list[tuple[str, subprocess.Popen, Any]] = []
    if rank == 0:
        export_all_submissions(plan, bench_root, official_cfg)
        write_json(export_marker, {"ready": True, "time": time.time()})
        drawai_procs = start_drawai_rules(plan, bench_root, official_cfg)
    else:
        deadline = time.monotonic() + 900
        while not export_marker.is_file():
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for rank 0 official submission exports")
            time.sleep(2)

    jobs = build_official_jobs(plan)
    active: dict[int, tuple[dict[str, Any], subprocess.Popen, Any]] = {}
    results: list[dict[str, Any]] = []
    cursor = 0

    try:
        while cursor < len(jobs) or active:
            for gpu_idx, (job, proc, lg) in list(active.items()):
                code = proc.poll()
                if code is not None:
                    lg.close()
                    done_marker = claims_root / job["job_id"] / "done.json"
                    record = {
                        "job_id": job["job_id"],
                        "rank": rank,
                        "gpu": devices[gpu_idx],
                        "returncode": code,
                        "finished": time.time(),
                    }
                    # Note: score_compass returns code 2 when an individual video has an undefined
                    # optical-flow/CoTracker domain while writing valid 01..10.json files; keep record!
                    write_json(done_marker, record)
                    results.append(record)
                    del active[gpu_idx]

            for gpu_idx in range(len(devices)):
                if gpu_idx in active:
                    continue
                claimed_job = None
                while cursor < len(jobs):
                    candidate = jobs[cursor]
                    cursor += 1
                    claim_dir = claims_root / candidate["job_id"]
                    if (claim_dir / "done.json").is_file():
                        continue
                    try:
                        claim_dir.mkdir()
                        claimed_job = candidate
                        break
                    except FileExistsError:
                        continue
                if claimed_job is None:
                    break

                run_dir = Path(claimed_job["run_dir"])
                cmd = [
                    os.environ.get("V2C_UV_BIN") or "uv",
                    "run",
                    "--no-project",
                    "--offline",
                    "--python",
                    str(agent_py),
                    "python",
                    "-u",
                    str(worker_script),
                    "--config",
                    str(official_cfg_path),
                    "--run",
                    str(run_dir),
                    "--output",
                    str(run_dir / "official_scores"),
                    "--model",
                    claimed_job["model_id"],
                    "--benchmark",
                    claimed_job["benchmark"],
                    "--rank",
                    str(claimed_job["shard"]),
                    "--world-size",
                    str(claimed_job["world_size"]),
                    "--blender-parallel",
                    "24",
                    "--video-pool-size",
                    "8",
                ]
                if official_cfg.get("cc_asset_cache"):
                    cmd += ["--cc-asset-cache", str(official_cfg["cc_asset_cache"])]

                child_env = {
                    k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")
                }
                child_env.update(
                    CUDA_VISIBLE_DEVICES=devices[gpu_idx],
                    PYTHONDONTWRITEBYTECODE="1",
                    OMP_NUM_THREADS="4",
                    OPENBLAS_NUM_THREADS="1",
                )
                lg = (node_dir / f"{claimed_job['job_id']}.log").open("w")
                proc = subprocess.Popen(
                    cmd,
                    env=child_env,
                    stdout=lg,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                active[gpu_idx] = (claimed_job, proc, lg)

            if active:
                time.sleep(0.5)

        drawai_results = []
        for mname, proc, lg in drawai_procs:
            code = proc.wait()
            lg.close()
            drawai_results.append({"mode": mname, "returncode": code})

        write_json(
            node_dir / "finished.json",
            {
                "rank": rank,
                "host": socket.gethostname(),
                "shards_executed": len(results),
                "results": results,
                "drawai_rules": drawai_results,
            },
        )
    finally:
        for _, proc, lg in active.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            lg.close()
        for _, proc, lg in drawai_procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            lg.close()


if __name__ == "__main__":
    main()
