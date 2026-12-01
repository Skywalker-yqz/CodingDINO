"""Submit independent official scoring shards for a two-run evaluation campaign."""

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from settings import ROOT, load

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--job-name", required=True)
p.add_argument("--receipts", type=Path, required=True)
a = p.parse_args()
a.receipts.mkdir(parents=True, exist_ok=True)
c = load(a.config)
worker_python = c["agent_runtime"] / "agent_venv/bin/python"
runs = json.loads(a.runs.read_text())
bykind = {r["kind"]: r for r in runs}
assert set(bykind) == {"images", "videos"}
for bench, kind, nodes in [
    ("video", "videos", 8),
    ("cc_hard", "images", 8),
    ("vfig", "images", 16),
    ("3dharnessbench", "images", 1),
]:
    receipt = a.receipts / f"score_{bench}.txt"
    if receipt.exists():
        raise RuntimeError(f"Refusing duplicate submission: {receipt}")
    r = bykind[kind]
    cmd = [
        str(worker_python),
        str(ROOT / "scripts/score_worker.py"),
        "--config",
        str(a.config.resolve()),
        "--run",
        r["run"],
        "--output",
        str(a.output.resolve()),
        "--model",
        r["mode"],
        "--benchmark",
        bench,
        "--wait",
    ]
    result = subprocess.run(
        [
            "sofy",
            "submit",
            "--job-name",
            a.job_name,
            "--name",
            f"v2c-{bench}-{r['mode']}",
            "--description",
            "Pinned official metrics; immutable submission; disjoint shards; no model regeneration",
            "--nodes",
            str(nodes),
            "--gpus-per-node",
            "1",
            "--cmd",
            shlex.join(cmd),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    receipt.write_text(result.stdout + result.stderr)
    print(result.stdout, result.stderr, flush=True)
    result.check_returncode()
