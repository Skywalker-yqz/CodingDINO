"""Fast prerequisite check; does not imply a CUDA/metric correctness test."""

import argparse
import json
import os
import shutil
from pathlib import Path

from settings import load

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
a = p.parse_args()
c = load(a.config)
checks = {k: v.exists() for k, v in c.items()}
for name in ["3dharness", "cc_hard", "vfig", "animweb", "compass"]:
    checks["python:" + name] = (c["runtime_root"] / name / "bin/python").exists()
for name in ["git", "uv"]:
    command = (os.environ.get("V2C_UV_BIN") or "uv") if name == "uv" else name
    checks["command:" + name] = shutil.which(command) is not None
checks["gym"] = (c["nemo_rl"] / "3rdparty/Gym-workspace/Gym/nemo_gym").is_dir()
checks["agent"] = (c["agent_runtime"] / "agent_venv/bin/python").exists()
print(json.dumps(checks, indent=2))
raise SystemExit(0 if all(checks.values()) else 1)
