"""One scoring worker, optionally waiting for immutable generation receipts.

All metric functions come from fixed official repositories. No model calls or
candidate selection occur here. Video workers overlap rendering with inference.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from settings import ROOT, environment, load

sys.path.insert(0, str(ROOT / "adapters"))
from export_submissions import export
from io_retry import read_json
from render_failure import candidate_execution_failure


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--benchmark",
        choices=["3dharnessbench", "cc_hard", "vfig", "video"],
        required=True,
    )
    p.add_argument(
        "--rank", type=int, default=int(os.environ.get("SOFY_NODE_RANK", "0"))
    )
    p.add_argument(
        "--world-size", type=int, default=int(os.environ.get("SOFY_NUM_NODES", "1"))
    )
    p.add_argument("--wait", action="store_true")
    p.add_argument("--stream-cc", action="store_true", help="Score completed CC-HARD pairs during generation; reuse the official scorer cache at final aggregation")
    p.add_argument("--metric-workers", type=int, default=1, help="Parallel video scoring processes, one per allocated GPU")
    p.add_argument("--stream-vfig", action="store_true", help="Score completed VFIG pairs during generation and reuse their scores")
    p.add_argument("--blender-parallel", type=int, default=24)
    p.add_argument("--video-pool-size", type=int, default=8)
    p.add_argument("--cc-asset-cache", type=Path, default=None)
    a = p.parse_args()
    c = load(a.config)
    env = environment(c)
    env["V2C_AGENT_RUNTIME"] = str(c["agent_runtime"])
    env["V2C_CAIRO_ROOT"] = str(c["cairo"])
    selected = (
        {"animweb_bench_official", "code2video_compass_v2v"}
        if a.benchmark == "video"
        else {a.benchmark}
    )
    cohort = [r for r in read_json(a.run / "cohort.json") if r["benchmark"] in selected]
    if a.benchmark == "3dharnessbench" and a.world_size != 1:
        raise ValueError("3D has one aggregate worker with internal render parallelism")
    cohort = cohort[a.rank :: a.world_size]
    assert cohort
    root = (
        a.output
        / ("video_shards" if a.benchmark == "video" else a.benchmark + "_shards")
        / str(a.rank)
    )
    root.mkdir(parents=True, exist_ok=True)

    def execute(name, cmd, cwd=None):
        print(name, flush=True)
        with (root / (name + ".log")).open("a") as log:
            r = subprocess.run(
                [str(v) for v in cmd],
                check=False,
                env=env,
                cwd=cwd,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        return {
            "stage": name,
            "returncode": r.returncode,
            "command": list(map(str, cmd)),
        }

    def python(name):
        return c["runtime_root"] / name / "bin/python"

    v1_agent = ROOT.parent / "vision2code_agentic_rl/scripts/agent_python.sh"
    legacy_agent = a.run / "source/RL/research/svg_agentic_rl/scripts/agent.sh"
    v1_frozen_agent = a.run / "source/RL/research/vision2code_agentic_rl/scripts/agent_python.sh"
    if v1_frozen_agent.is_file():
        agent = ["bash", v1_frozen_agent]
    elif v1_agent.is_file():
        agent = ["bash", v1_agent]
    else:
        agent = ["bash", legacy_agent]

    def cc_command(index):
        cmd = [
            python("cc_hard"), ROOT / "adapters/score_cc_hard.py",
            "--index", index, "--manifest",
            c["data_root"] / "vision2code/img_to_web/cc_hard/full/manifest.jsonl",
            "--data-root", c["data_root"], "--output", root,
            "--clip-checkpoint", c["models"] / "clip-vit-b32.pt",
        ]
        if a.cc_asset_cache is not None and a.cc_asset_cache.is_file():
            cmd += ["--asset-cache", a.cc_asset_cache]
        return cmd

    def vfig_command(index):
        return [python("vfig"), ROOT / "adapters/score_vfig.py",
                "--index", index, "--output", root, "--models", c["models"]]

    streamed = 0
    completed = set()
    records = {}
    state = root / "export_state.json"
    if state.exists():
        records = read_json(state)
        completed = set(records)
    expected = {r["sample_id"] for r in cohort}
    assert completed <= expected
    while completed != expected:
        ready = []
        for row in cohort:
            sid = row["sample_id"]
            path = a.run / "results/samples" / sid / "result.json"
            if (
                sid not in completed
                and path.exists()
                and read_json(path)["score"]["status"] != "pending_scoring"
            ):
                ready.append(sid)
        if not ready:
            if not a.wait:
                raise RuntimeError(
                    "Generation/auxiliary scoring incomplete; use --wait"
                )
            time.sleep(15)
            continue
        batch = root / "batches" / f"{len(completed):04d}_{time.time_ns()}"
        export(a.run, batch, set(ready))
        part = read_json(batch / "index.json")
        if a.benchmark == "video":
            r = execute(
                "render_batch",
                agent
                + [
                    ROOT / "adapters/render_videos.py",
                    "--index",
                    batch / "index.json",
                    "--harness",
                    a.run / "harness.json",
                    "--output",
                    root / "renders",
                    "--pool-size",
                    str(a.video_pool_size),
                ],
            )
            if r["returncode"]:
                raise RuntimeError("Renderer process failed")
        records.update({r["sample_id"]: r for r in part})
        completed.update(ready)
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, indent=2))
        tmp.replace(state)
        print("exported", len(completed), "/", len(expected), flush=True)
        if ((a.stream_cc and a.benchmark == "cc_hard") or (a.stream_vfig and a.benchmark == "vfig")) and completed != expected:
            submitted = sum(bool(r["submitted"]) for r in records.values())
            if submitted - streamed >= 4:
                partial = root / "streaming_index.json"
                partial.write_text(json.dumps(list(records.values()), indent=2))
                stage = execute(a.benchmark + "_streaming", (cc_command if a.benchmark == "cc_hard" else vfig_command)(partial))
                # Partial aggregates must never look like completed shard scores.
                summary = root / "summary.json"
                if summary.exists():
                    summary.replace(root / "summary.streaming.json")
                (root / "streaming_stage.json").write_text(json.dumps(stage, indent=2))
                streamed = submitted
    index = root / "index.json"
    index.write_text(json.dumps([records[r["sample_id"]] for r in cohort], indent=2))
    stages = []
    if a.benchmark == "cc_hard":
        stages.append(
            execute(
                "cc_hard",
                cc_command(index),
            )
        )
    elif a.benchmark == "vfig":
        stages.append(
            execute(
                "vfig",
                vfig_command(index),
            )
        )
    elif a.benchmark == "3dharnessbench":
        dest = a.output / "3dharnessbench"
        agent_name = (
            "harness-qwen27b" if a.model.startswith("qwen") else "harness-ds-high75"
        )
        stages.append(
            execute(
                "prepare_3d",
                [
                    sys.executable,
                    ROOT / "adapters/prepare_3dharness.py",
                    "--index",
                    index,
                    "--output",
                    dest,
                    "--agent",
                    agent_name,
                ],
            )
        )
        wrapper = root / "blender.sh"
        wrapper.write_text(
            "#!/bin/sh\nexport LD_LIBRARY_PATH="
            + shlex.quote(
                str(c["blender"].parent / "lib")
                + ":"
                + str(c["runtime_root"] / "browser_libs")
            )
            + "\nexec "
            + shlex.quote(str(c["blender"]))
            + ' --threads 4 "$@"\n'
        )
        wrapper.chmod(0o755)
        stages.append(
            execute(
                "3d",
                [
                    python("3dharness"),
                    "-m",
                    "metrics.evaluate",
                    "--data-path",
                    c["data_root"]
                    / "vision2code/img_to_3d/3dharnessbench/raw/benchmark",
                    "--agent",
                    agent_name,
                    "--setting",
                    "Single-view",
                    "--output-dir",
                    dest,
                    "--blender",
                    wrapper,
                    "--num-parallel",
                    str(a.blender_parallel),
                ],
                c["repos"] / "3DHarnessBench",
            )
        )
    else:
        stages.append(
            execute(
                "animweb",
                [
                    python("animweb"),
                    ROOT / "adapters/score_animweb.py",
                    "--workers", str(a.metric_workers),
                    "--index",
                    index,
                    "--renders",
                    root / "renders",
                    "--data",
                    c["data_root"] / "video2code/animweb_bench_official/raw/data",
                    "--output",
                    root / "animweb",
                    "--model",
                    a.model,
                ],
            )
        )
        stages.append(
            execute(
                "prepare_compass",
                [
                    sys.executable,
                    ROOT / "adapters/prepare_compass.py",
                    "--index",
                    index,
                    "--renders",
                    root / "renders",
                    "--data",
                    c["data_root"] / "video2code/compass_official_full",
                    "--output",
                    root / "compass",
                    "--model",
                    a.model,
                ],
            )
        )
        stages.append(
            execute(
                "compass",
                [
                    python("compass"),
                    ROOT / "adapters/score_compass.py",
                    "--workers", str(a.metric_workers),
                    "--root",
                    root / "compass",
                    "--output",
                    root / "compass_metrics",
                ],
            )
        )
        failures = []
        for r in records.values():
            if not r["submitted"]:
                continue
            folder = root / "renders" / r["benchmark"] / r["original_id"]
            if not (
                folder / "render_receipt.json"
            ).exists() and not candidate_execution_failure(
                folder / "render_error.json", r["artifact_sha256"]
            ):
                failures.append(r["sample_id"])
        (root / "render_errors.json").write_text(json.dumps(failures, indent=2))
        if failures:
            stages.append(
                {"stage": "render_errors", "returncode": 2, "samples": failures}
            )
    (root / "stages.json").write_text(json.dumps(stages, indent=2))
    if any(s["returncode"] for s in stages):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
