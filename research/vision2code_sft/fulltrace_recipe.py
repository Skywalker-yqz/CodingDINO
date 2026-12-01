# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve full-parameter medium-thinking SFT recipes (160k / 256k, MTP3, BF16 fast path)."""

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT = Path(__file__).resolve().parent
TEMPLATE_160K = PROJECT / "configs/sft_qwen27b_medium_fullparam_160k_mtp3.yaml"
TEMPLATE_256K = PROJECT / "configs/sft_qwen27b_medium_fullparam_256k_mtp3.yaml"
DEFAULT_TEMPLATE = TEMPLATE_160K
DEFAULT_MODEL = "./models/Qwen3.5-27B"
DEFAULT_H800_RUNTIME = PROJECT.parents[1] / "runtime/learner"


def _load_template(path: Path) -> dict[str, Any]:
    text = path.read_text()
    if path.suffix in {".yaml", ".yml"}:
        return yaml.safe_load(text)
    return json.loads(text)


def configuration(
    template: Path,
    manifest_path: Path,
    output: Path,
    nodes: int = 16,
    *,
    fast_sft: bool = True,
    max_seq_len: int | None = None,
    model_path: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Build a full-parameter (non-LoRA) SFT MasterConfig dict from a sealed manifest."""
    manifest = json.loads(manifest_path.read_text())
    value = _load_template(template)
    for key in ("robot_sft_dataset", "robot_trajectory_sft", "robot_runtime_root"):
        value.pop(key, None)

    seq_len = max_seq_len or int(
        value["policy"].get("max_total_sequence_length") or 163840
    )
    mode = manifest.get("mode", "think")
    policy = value["policy"]
    policy.update(
        model_name=model_path,
        reference_model_name=model_path,
        worker_extension_cls_fqn="gpu_worker.FullTraceGPUWorker",
        max_total_sequence_length=seq_len,
        logprob_chunk_size=1024,
    )
    # Enforce full-parameter fine-tuning (LoRA / PEFT explicitly rejected)
    if (
        policy.get("megatron_cfg", {}).get("peft", {}).get("enabled")
        or policy.get("automodel_cfg", {}).get("lora_cfg", {}).get("enabled")
    ):
        raise ValueError("Full-parameter SFT is required; LoRA/PEFT templates are not allowed")
    policy.setdefault("automodel_cfg", {}).setdefault("lora_cfg", {})["enabled"] = False
    policy["megatron_cfg"].setdefault("peft", {})["enabled"] = False

    thinking_enabled = mode in {"think", "think_medium"}
    policy["tokenizer"].update(
        name=model_path,
        tokenizer_kwargs={},
        chat_template_kwargs=dict(
            enable_thinking=thinking_enabled,
            preserve_thinking=thinking_enabled,
            reasoning_effort="medium",
        ),
    )
    for block_name in ("dynamic_batching", "sequence_packing"):
        if block_name in policy:
            policy[block_name].update(
                train_mb_tokens=seq_len,
                logprob_mb_tokens=seq_len,
            )

    parallel = policy["megatron_cfg"]
    parallel.update(
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=2,
        context_parallel_size=2,
        num_layers_in_first_pipeline_stage=None,
        num_layers_in_last_pipeline_stage=None,
        mtp_num_layers=3,
        mtp_use_repeated_layer=True,
        mtp_loss_scaling_factor=0.1,
        mtp_detach_heads=False,
        gradient_accumulation_fusion=False,
        train_iters=manifest["steps_per_epoch"],
    )
    parallel["optimizer"].update(lr=5e-6, min_lr=1e-6)
    parallel["scheduler"].update(
        lr_decay_iters=manifest["steps_per_epoch"],
        lr_warmup_iters=min(20, max(1, manifest["steps_per_epoch"] // 5)),
        lr_warmup_init=1e-6,
    )
    parallel.setdefault("env_vars", {}).update(V2C_MTP_LOGIT_CHUNK="1024")
    value["cluster"].update(num_nodes=nodes, gpus_per_node=8)
    value["checkpointing"].update(
        checkpoint_dir=str(output / "checkpoints"),
        metric_name=None,
        keep_top_k=0,
        ft_keep_latest_k=1,
        save_period=50,
        ft_save_period=50,
        save_optimizer=True,
    )
    value["logger"]["log_dir"] = str(output / "logs")
    value["logger"]["wandb"]["name"] = f"v2c-fullparam-{mode}-medium-mtp3"
    value["sft"].update(
        max_num_epochs=1,
        max_num_steps=manifest["steps_per_epoch"],
        only_unmask_final=False,
    )
    value["data"].update(
        max_input_seq_length=seq_len,
        shuffle=False,
        num_workers=0,
    )
    value["data"]["train"] = {"data_path": str(manifest_path)}
    value["fulltrace_dataset"] = str(manifest_path)
    value["fulltrace_runtime"] = str(Path(os.environ.get("V2C_LEARNER_RUNTIME", DEFAULT_H800_RUNTIME)).resolve())
    if fast_sft:
        apply_fast_sft(value)
    return value


def apply_fast_sft(value: dict[str, Any]) -> None:
    """Enable native BF16 SFT, 4096-token chunked NLL/MTP, and node-local vision cache."""
    policy = value["policy"]
    policy.update(
        worker_extension_cls_fqn="fast_sft_worker.FastSFTGPUWorker",
        precision="bfloat16",
    )
    parallel = policy["megatron_cfg"]
    parallel.update(pipeline_dtype="bfloat16", empty_unused_memory_level=0)
    parallel["model_overrides"]["fp32_residual_connection"] = False
    parallel["optimizer"].update(params_dtype="bfloat16", bf16=True, fp16=False)
    parallel["env_vars"].update(
        SVG_LOGPROB_ALIGNMENT="legacy",
        V2C_MTP_LOGIT_CHUNK="4096",
        ROBOT_CHECKPOINT_INPUT_CPU_OFFLOAD="0",
        ROBOT_LOGITS_CPU_OFFLOAD="0",
        V2C_SFT_CHECKPOINT_CPU_OFFLOAD="0",
        V2C_SFT_LOGITS_CPU_OFFLOAD="0",
    )
    if policy["megatron_cfg"]["peft"]["enabled"]:
        raise ValueError("LoRA/PEFT is disabled; full-parameter SFT is required")
    value["fulltrace_performance"] = dict(
        local_vision=True,
        numerical_profile="native_bf16_sft_v1",
        startup_cache_namespace="native-bf16-sft-v1",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--seq-len", type=int, choices=[163840, 204800, 262144])
    parser.add_argument(
        "--fast-sft",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use native BF16 + NodeVisionCache fast SFT worker (default: enabled)",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "configs").mkdir()
    value = configuration(
        args.template,
        args.manifest.resolve(),
        args.output.resolve(),
        args.nodes,
        fast_sft=args.fast_sft,
        max_seq_len=args.seq_len,
        model_path=str(Path(args.model).resolve()),
    )
    (args.output / "configs/sft.json").write_text(json.dumps(value, indent=2) + "\n")
    print(
        json.dumps(
            {
                "campaign": str(args.output),
                "full_parameter": not value["policy"]["megatron_cfg"]["peft"]["enabled"],
                "thinking": value["policy"]["tokenizer"]["chat_template_kwargs"],
                "max_total_sequence_length": value["policy"]["max_total_sequence_length"],
                "mtp_num_layers": value["policy"]["megatron_cfg"]["mtp_num_layers"],
                "fast_sft": args.fast_sft,
                "nodes": value["cluster"]["num_nodes"],
                "gpus_per_node": value["cluster"]["gpus_per_node"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
