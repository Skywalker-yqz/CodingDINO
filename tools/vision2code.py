#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified Vision2Code CLI entrypoint (Harness v1, Inference, Agentic RL, Full-Param SFT)."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys


def _resolve(workspace: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (workspace / p)


def _launcher_command(value: str) -> str:
    # Preserve virtualenv symlinks and look up bare program names on PATH.
    return os.path.abspath(value) if os.sep in value else value


def main() -> None:
    workspace = Path(__file__).resolve().parents[1]
    manifest = json.loads((workspace / "configs/vision2code/active_stack.json").read_text())
    checkout = _resolve(workspace, manifest["checkout"])
    project = _resolve(checkout, manifest.get("rl_project", "research/vision2code_agentic_rl"))

    if sys.argv[1:2] == ["sft"]:
        if os.environ.get("V2C_SFT_DEPLOYMENT"):
            sft_cfg_path = Path(os.environ["V2C_SFT_DEPLOYMENT"]).resolve()
        else:
            sft_cfg_path = _resolve(workspace, manifest["sft_config"])
        sft_proj = (
            manifest["sft_project"]
            if Path(manifest["sft_project"]).is_absolute()
            else str(_resolve(checkout, manifest["sft_project"]))
        )
        profile = json.loads(sft_cfg_path.read_text())
        env = dict(
            os.environ,
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=sft_proj,
            V2C_SFT_DEPLOYMENT=str(sft_cfg_path),
            UV_PYTHON_PREFERENCE="only-system",
        )
        env.pop("PYTHONHOME", None)
        for key in list(env):
            if key.lower().endswith("_proxy"):
                env.pop(key, None)
        output = Path(profile["output_root"])
        output.mkdir(parents=True, exist_ok=True)
        uv = _launcher_command(shutil.which(profile["uv"]) or profile["uv"])
        cpu_python = _launcher_command(profile["cpu_python"])
        if sys.argv[2:3] != ["prepare"]:
            os.chdir(output)
        command = [
            uv,
            "run",
            "--no-project",
            "--offline",
            "--python",
            cpu_python,
            "python",
            "-B",
            str(Path(sft_proj) / "cli.py"),
            *sys.argv[2:],
        ]
        os.execve(command[0], command, env)

    import hashlib

    lock = json.loads((workspace / "configs/vision2code/harness_source_manifest.json").read_text())
    for name, digest in lock["files"].items():
        if hashlib.sha256((workspace / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(
                "Harness source changed; revalidate the v1 source manifest: " + name
            )

    if sys.argv[1:2] == ["harness"]:
        del sys.argv[1]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "status",
            "doctor",
            "test",
            "infer",
            "rl",
            "python",
            "sft",
            "harness",
        ],
    )
    args = parser.parse_args(sys.argv[1:2])
    extra = sys.argv[2:]
    if extra[:1] == ["--"]:
        extra = extra[1:]

    if args.command == "status":
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    if args.command == "rl":
        if extra[:1] == ["train"]:
            script = project / "scripts/train_rl.sh"
            os.execv("/bin/bash", ["bash", str(script), *extra[1:]])
        script = project / "scripts/prepare_campaign.sh"
        sub_args = extra[1:] if extra[:1] == ["prepare"] else extra
        os.execv("/bin/bash", ["bash", str(script), *sub_args])

    if args.command == "infer":
        script = project / "scripts/infer.sh"
        os.execv("/bin/bash", ["bash", str(script), *extra])

    runtime = manifest["runtime"]
    state = Path(os.environ["V2C_STATE_ROOT"]).absolute() if os.environ.get("V2C_STATE_ROOT") else _resolve(workspace, manifest["state_root"])
    for name in ["tmp", "cache", "uv_cache"]:
        (state / name).mkdir(parents=True, exist_ok=True)
    agent_rt = os.environ.get("V2C_AGENT_RUNTIME")
    openhands_path = (Path(agent_rt).resolve() / "OpenHands") if agent_rt else _resolve(workspace, runtime["openhands"])
    dep_root = os.environ.get("V2C_RL_DEPENDENCIES") or os.environ.get("SVG_RL_DEPENDENCIES")
    gym = Path(dep_root).resolve() / "Gym-workspace/Gym" if dep_root else _resolve(workspace, runtime["gym"])
    py_paths = [
        str(project / "src/vision2code_agentic_rl/harness/vision2code_harness_v1/vendor"),
        str(project / "src"),
        str(checkout),
        str(openhands_path),
        str(gym),
    ]
    if os.environ.get("PYTHONPATH"):
        py_paths.extend(os.path.abspath(p) for p in os.environ["PYTHONPATH"].split(os.pathsep))
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(py_paths),
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(state / "tmp"),
        XDG_CACHE_HOME=str(state / "cache"),
        UV_CACHE_DIR=str(state / "uv_cache"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        OPENHANDS_FORCE_VISION="1",
        LOG_LEVEL="CRITICAL",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        DIVERSIFY_TOOL_NAMES="false",
        CAMEL_CASE_TOOL_NAMES="false",
    )
    for key in ("V2C_STATE_ROOT", "V2C_RL_DEPENDENCIES", "SVG_RL_DEPENDENCIES", "V2C_AGENT_RUNTIME"):
        if env.get(key):
            env[key] = os.path.abspath(env[key])
    env.pop("PYTHONHOME", None)
    for key in list(env):
        if key.lower().endswith("_proxy"):
            env.pop(key, None)

    default_agent_py = str(Path(agent_rt).resolve() / "agent_venv/bin/python") if agent_rt and (Path(agent_rt) / "agent_venv/bin/python").is_file() else runtime["python"]
    py_bin = _launcher_command(os.environ.get("V2C_AGENT_PYTHON", default_agent_py))
    uv_bin = _launcher_command(os.environ.get("V2C_UV_BIN", runtime["uv"]))
    if py_bin != "python3" and shutil.which(uv_bin):
        prefix = [uv_bin, "run", "--no-project", "--offline", "--python", py_bin, "python", "-B"]
    else:
        prefix = [py_bin, "-B"]

    qwen_cfg = str(_resolve(workspace, manifest["qwen_harness_config"]))
    if args.command == "doctor":
        code = """import json
from pathlib import Path
from vision2code_agentic_rl.harness.vision2code_harness_v1 import VERSION
from vision2code_agentic_rl.harness.vision2code_harness_v1.config import Vision2CodeConfig
from vision2code_agentic_rl.harness.vision2code_harness_v1.data import read_task_prompts
from vision2code_agentic_rl.paths import PROJECT_ROOT
import vision2code
c=Vision2CodeConfig.model_validate_json(Path(CONFIG).read_text())
assert VERSION=='vision2code_harness_v1' and c.harness_version=='vision2code_harness_v1'
assert len(read_task_prompts(PROJECT_ROOT/'configs/harness/task_prompts.yaml'))==10
assert 'vision2code_harness_v1/vendor' in vision2code.__file__
print(json.dumps(dict(status='ok',harness=VERSION,backend=vision2code.__file__,tasks=10,budget=dict(model=c.max_model_calls,tools=c.max_tool_calls,renders=c.max_renders,output=c.max_output_tokens,turn=c.max_turn_tokens,context=c.context_tokens)),indent=2))
""".replace("CONFIG", repr(qwen_cfg))
        command = prefix + ["-c", code]
    elif args.command == "test":
        command = prefix + [
            "-m",
            "pytest",
            "-q",
            "tests/unit/test_vision2code_agentic_rl.py",
            "tests/unit/test_sandbox_cancellation.py",
            "-p",
            "no:cacheprovider",
            *extra,
        ]
    else:
        if not extra:
            parser.error("python requires upstream Python arguments")
        command = prefix + extra
    os.chdir(project)
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
