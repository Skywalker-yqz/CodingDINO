"""Capture actual package versions without importing GPU libraries or exporting secrets."""

import argparse
import concurrent.futures
import json
import subprocess
from pathlib import Path

from settings import ROOT, load

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
a = p.parse_args()
c = load(a.config)
code = 'import importlib.metadata as m,json,sys; print(json.dumps({"python":sys.version,"packages":{d.metadata["Name"]:d.version for d in m.distributions() if d.metadata["Name"]}}))'


def one(name):
    python = (
        c["agent_runtime"] / "agent_venv/bin/python"
        if name == "agent"
        else c["runtime_root"] / name / "bin/python"
    )
    data = json.loads(subprocess.check_output([str(python), "-c", code], text=True))
    metadata = {
        "python": data["python"],
        "package_count": len(data["packages"]),
        "requirements": f"../requirements/{name}.txt",
    }
    (ROOT / "locks" / f"env-{name}.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    (ROOT / "requirements" / f"{name}.txt").write_text(
        "\n".join(
            f"{k}=={v}"
            for k, v in sorted(data["packages"].items(), key=lambda x: x[0].lower())
        )
        + "\n"
    )
    print(name, len(data["packages"]), flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    list(ex.map(one, ["agent", "3dharness", "cc_hard", "vfig", "animweb", "compass"]))
