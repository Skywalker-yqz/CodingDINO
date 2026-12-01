# SPDX-License-Identifier: Apache-2.0
"""Build compiled TP4 vLLM OpenAI server commands for Vision2Code Harness v1 evaluation."""

from __future__ import annotations

import json
import os
import shutil
import socket
from pathlib import Path
from typing import Any

from vision2code_agentic_rl.runtime.environment import compile_cache_environment


def find_free_port() -> int:
    with socket.socket() as handle:
        handle.bind(("0.0.0.0", 0))
        return int(handle.getsockname()[1])


def seed_compile_cache(cache_dir: Path, replica_index: int) -> None:
    """Reuse existing compiled Triton/Inductor/vLLM artifacts on local /tmp if present."""
    if cache_dir.exists():
        return
    candidates = sorted(
        Path("/tmp").glob("svg-compile-*"), key=lambda p: p.stat().st_mtime, reverse=True
    ) + sorted(
        Path("/tmp").glob("v2c-compile-*"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for parent in candidates:
        if not parent.is_dir():
            continue
        matches = list(parent.glob(f"*replica{replica_index}"))
        for src in matches:
            if src.is_dir() and (src / "vllm").is_dir():
                cache_dir.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copytree(src, cache_dir, symlinks=True)
                    return
                except OSError:
                    shutil.rmtree(cache_dir, ignore_errors=True)


def build_vllm_server_command(
    server_cfg: dict[str, Any],
    *,
    eval_root: Path,
    replica_name: str,
    replica_index: int,
    port: int,
    devices: list[str],
    base_env: dict[str, str],
    task_id: int,
    rl_root: Path,
) -> tuple[list[str], dict[str, str]]:
    """Construct the aligned TP4 vLLM serving command and isolated environment."""
    context_tokens = int(server_cfg["context_tokens"])
    max_num_seqs = int(server_cfg.get("max_num_seqs_per_replica", 24))
    mtp_steps = int(server_cfg.get("mtp_steps", 3))
    splits = 16 if context_tokens >= 163840 else 12
    gdn_export_root = server_cfg.get("gdn_export_root")
    worker_cls = (
        "harness_v1_eval.mix60_worker.Mix60BenchWorker"
        if gdn_export_root
        else "vision2code_agentic_rl.inference.precision_worker.PrecisionWorker"
    )

    options: dict[str, Any] = {
        "model": str(server_cfg["model_weights"]),
        "served_model_name": server_cfg.get("served_model_name", "Qwen3.5-27B"),
        "host": "0.0.0.0",
        "port": port,
        "tensor_parallel_size": len(devices),
        "dtype": "bfloat16",
        "kv_cache_dtype": "auto",
        "logprobs_mode": "raw_logprobs",
        "gpu_memory_utilization": float(server_cfg.get("gpu_memory_utilization", 0.80)),
        "max_model_len": context_tokens,
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": int(server_cfg.get("max_num_batched_tokens", 8192)),
        "mm_processor_cache_gb": 0,
        "limit_mm_per_prompt": {"image": 512},
        "skip_mm_profiling": True,
        "gdn_prefill_backend": "triton",
        "enable_prefix_caching": True,
        "trust_remote_code": True,
        "seed": int(server_cfg.get("seed", 20261110)),
        "tool_call_parser": "qwen3_coder",
        "enable_auto_tool_choice": True,
        "reasoning_parser": "qwen3",
        "default_chat_template_kwargs": {
            "enable_thinking": False,
            "preserve_thinking": True,
            "reasoning_effort": "medium",
        },
        "mamba_cache_mode": "align",
        "worker_cls": worker_cls,
        "block_size": 1600,
        "mamba_ssm_cache_dtype": "float32",
        "compilation_config": {"pass_config": {"fuse_allreduce_rms": False}},
        "attention_config": {
            "flash_attn_version": 4,
            "flash_attn_max_num_splits_for_cuda_graph": splits,
        },
        "hf_overrides": {"head_dtype": "bfloat16"},
        "async_scheduling": True,
    }
    if mtp_steps > 0:
        options["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": mtp_steps,
            "rejection_sample_method": "standard",
        }

    vllm_python = Path(server_cfg["vllm_python"])
    learner_packages = Path(server_cfg["vllm_learner_packages"])
    inference_packages = vllm_python.parent.parent / "lib/python3.13/site-packages"

    command = [
        base_env.get("V2C_UV_BIN") or "uv",
        "run",
        "--no-project",
        "--offline",
        "--python",
        str(vllm_python),
        "python",
        "-u",
        "-m",
        "vllm.entrypoints.openai.api_server",
    ]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            command.append(flag if value else "--no-" + key.replace("_", "-"))
        elif value is not None:
            command.extend(
                [flag, json.dumps(value) if isinstance(value, (dict, list)) else str(value)]
            )

    env = {k: v for k, v in base_env.items() if not k.lower().endswith("_proxy")}
    py_paths = [
        str(rl_root / "research/vision2code_bench"),
        str(rl_root / "research/vision2code_agentic_rl/src"),
        str(
            rl_root
            / "research/vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/vendor"
        ),
        str(rl_root),
    ]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])

    env.update(
        CUDA_VISIBLE_DEVICES=",".join(devices),
        PYTHONPATH=os.pathsep.join(py_paths),
        PYTHONDONTWRITEBYTECODE="1",
        VLLM_ALLREDUCE_USE_SYMM_MEM="0",
        VLLM_FLASHINFER_ALLREDUCE_BACKEND="trtllm",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_GDN_DECODE_KERNEL="triton",
        SVG_VLLM_PRESERVE_MM_PREFIX_PAYLOAD="1",
        SVG_VLLM_MM_PREFIX_REPLAY_WORKAROUND="1",
        SVG_LEARNER_PACKAGES=str(learner_packages),
        SVG_INFERENCE_PACKAGES=str(inference_packages),
        CUDNN_HOME=str(learner_packages / "nvidia/cudnn"),
        CUDNN_PATH=str(learner_packages / "nvidia/cudnn"),
        V2C_EVALUATION_ROOT=str(eval_root),
        V2C_REPLICA_NAME=replica_name,
        V2C_TASK_STORAGE_ROOT=str(eval_root),
        SVG_TASK_STORAGE_ROOT=str(eval_root),
    )
    if gdn_export_root:
        env["V2C_MIX60_EXPORT_ROOT"] = str(gdn_export_root)
        env["V2C_EXPECTED_CHECKPOINT_STEP"] = str(server_cfg.get("checkpoint_step", 60))

    lib_paths = [str(p) for p in server_cfg.get("vllm_library_paths", [])]
    if env.get("LD_LIBRARY_PATH"):
        lib_paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_paths)

    cache_root = Path(f"/tmp/v2c-compile-{task_id}") / replica_name
    seed_compile_cache(cache_root, replica_index)
    env.update(compile_cache_environment(cache_root, local_task_id=task_id))

    service_dir = eval_root / "qwen_service" / replica_name
    service_dir.mkdir(parents=True, exist_ok=True)
    (service_dir / "deployment.json").write_text(
        json.dumps(
            {
                "backend": "vllm",
                "harness_version": "vision2code_harness_v1",
                "weights": str(server_cfg["model_weights"]),
                "gdn_export_root": str(gdn_export_root) if gdn_export_root else None,
                "visible_devices": ",".join(devices),
                "host": socket.gethostname(),
                "port": port,
                "options": options,
                "command": command,
            },
            indent=2,
        )
        + "\n"
    )
    return command, env
