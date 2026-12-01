"""Freeze committed NemoRL, explicit runtime config and full benchmark cohort."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from settings import ROOT, environment, load

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--kind", choices=["images", "videos"], required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--model", required=True)
p.add_argument("--endpoint", required=True)
p.add_argument("--effort", type=int, default=75)
p.add_argument("--no-thinking", action="store_true")
p.add_argument("--harness-config", type=Path, default=ROOT / "configs/harness.example.json")
p.add_argument("--launch-config", type=Path, default=ROOT / "configs/launch.example.json")
a = p.parse_args()
c = load(a.config)
run = a.output.resolve()
run.mkdir(parents=True, exist_ok=False)
source = run / "source/RL"
source.mkdir(parents=True)
revision = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=c["nemo_rl"], text=True
).strip()
with tempfile.NamedTemporaryFile(suffix=".tar") as tmp:
    subprocess.run(
        [
            "git",
            "archive",
            "--format=tar",
            "--output",
            tmp.name,
            revision,
            "research/svg_agentic_rl",
            "nemo_rl",
            "pyproject.toml",
            "uv.lock",
        ],
        cwd=c["nemo_rl"],
        check=True,
    )
    with tarfile.open(tmp.name) as archive:
        archive.extractall(source, filter="data")
gym = c["nemo_rl"] / "3rdparty/Gym-workspace/Gym"
assert (gym / "nemo_gym").is_dir(), "Initialize pinned Gym submodule first"
(source / "3rdparty/Gym-workspace").mkdir(parents=True)
(source / "3rdparty/Gym-workspace/Gym").symlink_to(
    gym.resolve(), target_is_directory=True
)
project = source / "research/svg_agentic_rl"
shutil.copy2(
    ROOT / "configs" / f"benchmarks-{a.kind}.yaml",
    project / "configs/vision2code_harness_v2_benchmarks.yaml",
)
h = json.loads(a.harness_config.read_text())
h.update(thinking=not a.no_thinking, deepseek_reasoning_effort=a.effort)
(run / "harness.json").write_text(json.dumps(h, indent=2))
l = json.loads(a.launch_config.read_text())
l.update(
    data_root=str(c["data_root"]),
    dino_model=str(c["dinov2_large"]),
    dino_preprocessor=str(c["dinov2_large"] / "preprocessor_config.json"),
    ffmpeg_bin=str(c["ffmpeg"].parent),
    scoring_library_paths=[str(c["cuda_compat"]), str(c["torch_libraries"])],
    endpoint=a.endpoint,
    model=a.model,
    system_prompt=str(project / "configs/vision2code_harness_v2_system.j2"),
)
(run / "launch.json").write_text(json.dumps(l, indent=2))
code = "from pathlib import Path; import json,sys; from svg_agentic_rl.harness.vision2code_harness_v1.data import read_cohort; Path(sys.argv[3]).write_text(json.dumps(read_cohort(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))"
subprocess.run(
    [
        "bash",
        str(project / "scripts/agent.sh"),
        "-c",
        code,
        str(c["data_root"]),
        str(project / "configs/vision2code_harness_v2_benchmarks.yaml"),
        str(run / "cohort.json"),
    ],
    env=environment(c),
    check=True,
)
manifest = {
    "nemo_rl_commit": revision,
    "gym_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=gym, text=True
    ).strip(),
    "files_sha256": {
        str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in project.rglob("*")
        if p.is_file()
    },
}
(run / "source_manifest.json").write_text(json.dumps(manifest, indent=2))
print(run)
