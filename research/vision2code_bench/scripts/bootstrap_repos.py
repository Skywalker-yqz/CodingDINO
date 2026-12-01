"""Checkout fixed official revisions, apply audited compatibility patches, resolve paths."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from settings import ROOT, load

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--local-source", type=Path)
a = p.parse_args()
c = load(a.config)
for spec in json.loads((ROOT / "locks/official-repos.json").read_text()):
    dest = c["repos"] / spec["name"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        marker = dest / ".v2c-bootstrap.json"
        if (
            marker.exists()
            and json.loads(marker.read_text()) == spec
        ):
            continue
        raise RuntimeError(f"Existing unmanaged checkout: {dest}")
    src = str(a.local_source / spec["name"]) if a.local_source else spec["url"]
    subprocess.run(["git", "clone", "--no-checkout", src, str(dest)], check=True)
    subprocess.run(
        ["git", "checkout", "--detach", spec["commit"]], cwd=dest, check=True
    )
    patch = ROOT / "patches" / f"{spec['name']}.patch"
    assert hashlib.sha256(patch.read_bytes()).hexdigest() == spec["patch_sha256"]
    if patch.stat().st_size:
        subprocess.run(["git", "apply", str(patch)], cwd=dest, check=True)
    if spec["name"] == "3DHarnessBench":
        file = dest / "core/harness/agent_registry.py"
        file.write_text(
            file.read_text().replace(
                "AGENT_CHOICES = (", 'AGENT_CHOICES = (\n    "harness-ds-high75",'
            )
        )
    if a.local_source:
        # Large published checkpoints stay outside git. Local reuse is explicit.
        assets = {
            "AnimWeb": ["utils/GPA-GUI-Detector/model.pt"],
            "Code2Video-Compass": ["evaluation/09_appearance_fidelity/models"],
        }.get(spec["name"], [])
        for rel in assets:
            target = dest / rel
            source = (a.local_source / spec["name"] / rel).resolve()
            if target.is_file():
                target.unlink()
            if target.is_dir():
                shutil.rmtree(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source, target_is_directory=source.is_dir())
    (dest / ".v2c-bootstrap.json").write_text(json.dumps(spec, indent=2))
print("Pinned repositories ready")
