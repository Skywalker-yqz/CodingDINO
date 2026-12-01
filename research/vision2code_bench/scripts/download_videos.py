"""Download pinned official releases, leaving media acquisition explicit."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from settings import ROOT, load

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--benchmark", choices=["animweb", "compass"], required=True)
a = p.parse_args()
c = load(a.config)
spec = json.loads((ROOT / "locks/video-data-sources.json").read_text())[a.benchmark]
folder = (
    "animweb_bench_official" if a.benchmark == "animweb" else "compass_official_full"
)
patterns = (
    None
    if a.benchmark == "animweb"
    else [
        "all/v2v/*",
        "reference_sources.json",
        "manifest.json",
        "README.md",
        "schema.json",
    ]
)
snapshot_download(
    spec["repo"],
    repo_type="dataset",
    revision=spec["revision"],
    local_dir=c["data_root"] / "video2code" / folder / "raw",
    max_workers=4,
    allow_patterns=patterns,
)
