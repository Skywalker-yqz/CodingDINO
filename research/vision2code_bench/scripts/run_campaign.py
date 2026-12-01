"""Thin launcher: keep the single maintained harness implementation in NemoRL."""

import argparse
import subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--endpoint", required=True)
p.add_argument("--concurrency", type=int, default=128)
p.add_argument("--render-concurrency", type=int, default=32)
p.add_argument("--distributed", action="store_true")
a = p.parse_args()
script = a.runs[0] / "source/RL/research/svg_agentic_rl/scripts/agent.sh"
cmd = [
    "bash",
    str(script),
    "-u",
    "-m",
    "svg_agentic_rl.harness.vision2code_harness_v2.launch_campaign",
    "--runs",
    *map(str, a.runs),
    "--output",
    str(a.output),
    "--endpoint",
    a.endpoint,
    "--concurrency",
    str(a.concurrency),
    "--render-concurrency",
    str(a.render_concurrency),
]
if a.distributed:
    cmd.append("--distributed")
raise SystemExit(subprocess.call(cmd))
