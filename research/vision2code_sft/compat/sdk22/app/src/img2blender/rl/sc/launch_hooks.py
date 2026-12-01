"""Explicit SC allocation/driver hooks; the synchronous launcher stays default."""

import sys
from pathlib import Path

from img2blender.rl.topology import Topology
from img2blender.storage import read_json, write_json


def topology(config):
    p, c = config["policy"], config["cluster"]
    g, a = p["generation"], config["async_rl"]
    resources = g["colocated"]["resources"]
    total = c["num_nodes"] * c["gpus_per_node"]
    rollout = resources["num_nodes"] * resources["gpus_per_node"]
    colocated = g["colocated"]["enabled"]
    learner = total if colocated else total - rollout
    if (total, rollout, learner) != ((128, 128, 128) if colocated else (128, 96, 32)):
        raise ValueError("SC requires 128 shared GPUs or dedicated 96+32")
    if (c["num_nodes"], c["gpus_per_node"]) != (8, 16):
        raise ValueError("Unexpected node placement")
    if bool(a["colocated_partial_rollout"]) != colocated:
        raise ValueError("Partial colocation and resource configuration disagree")
    if (config["grpo"]["num_prompts_per_step"], config["grpo"]["num_generations_per_prompt"],
        p["train_global_batch_size"], a["rollout_prompts_per_batch"]) != (6, 8, 48, 8):
        raise ValueError("SC samples 8×8 and updates 6×8")
    if g["vllm_cfg"]["tensor_parallel_size"] != 4:
        raise ValueError("Keep qualified TP4 serving")
    m = p["megatron_cfg"]
    if (m["tensor_model_parallel_size"], m["pipeline_model_parallel_size"],
        m["context_parallel_size"]) != (4, 2, 2):
        raise ValueError("Keep qualified learner model-parallel topology")
    return Topology(8, 16, learner, rollout, rollout // 4, 6, 8, 48)


def driver_command(config, address, output, step, qualification=None, production=False):
    command = [sys.executable, "-u", "-m", "img2blender.rl.sc.train",
            "--config", str(config), "--ray-address", address,
            "--run-dir", str(output / "training"), "--through-step", str(step)]
    if qualification is not None:
        command += ["--qualification", str(qualification)]
    if production:
        command += ["--production"]
    return command


def record_execution(output):
    """Execution receipt only. Do not promote unqualified async runs to production."""
    root = Path(output) / "training"
    for step in (1, 2):
        start = read_json(root / f"restore_to_{step}.json")
        end = read_json(root / f"controller_to_{step}.json")
        if start["current_step"] != step - 1 or end["train_steps"] != step:
            raise RuntimeError("SingleController did not execute the requested restored step")
    receipt = dict(passed=True, scope="SC two-process step execution only",
                   production_qualified=False,
                   outstanding=["optimizer/RNG/data-cursor tensor recovery audit",
                                "partial token-version and post-refit same-version parity"],
                   evidence=[str(root / f"controller_to_{s}.json") for s in (1, 2)])
    write_json(Path(output) / "execution.json", receipt)
    return receipt
