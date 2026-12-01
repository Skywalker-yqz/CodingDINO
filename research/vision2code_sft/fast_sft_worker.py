# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native BF16 SFT without RL inference-alignment arithmetic or media services."""

import json
import os
import time
from pathlib import Path
from typing import Any

import ray
import torch
import torch.distributed as dist

from nemo_rl.models.policy.workers.megatron_policy_worker import (
    MegatronPolicyWorkerImpl,
)


@ray.remote
class FastSFTGPUWorker(MegatronPolicyWorkerImpl):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # These adapters depend on the optional Megatron GPU environment.
        from dataset_helper_cache import install as install_helpers
        from efficient_nll import install, install_cpu_offload
        from local_vision import NodeVisionCache
        from mtp_runtime import before_model_setup
        from sft_model_compat import configure_model
        from sft_model_compat import install as install_sft_compat

        install_helpers()
        policy_config = kwargs.get("config", args[0] if args else None)
        mtp_depth = int(policy_config["megatron_cfg"].get("mtp_num_layers") or 0)
        self._mtp_runtime_contract = before_model_setup(mtp_depth)
        install_sft_compat()
        self._nll_contract = install()
        self.checkpoint_input_offload_blocks = 0
        self.vision_cache = NodeVisionCache(
            Path(os.environ["V2C_SFT_MANIFEST"]),
            Path(os.environ["V2C_SFT_PIXEL_CACHE"]),
            os.environ["V2C_SFT_MANIFEST_SHA256"],
        )
        super().__init__(*args, **kwargs)
        configure_model(self.model)
        if self.cfg["megatron_cfg"].get("peft", {}).get("enabled", False):
            self._validate_lora_parameters()
        if os.environ.get("V2C_SFT_CHECKPOINT_CPU_OFFLOAD", "0") == "1":
            from activation_offload import (
                install_checkpoint_input_offload,
            )

            self.checkpoint_input_offload_blocks = install_checkpoint_input_offload(
                self.model
            )
        if os.environ.get("V2C_SFT_LOGITS_CPU_OFFLOAD", "0") == "1":
            from logits_offload import (
                install_logits_cpu_offload,
            )

            install_logits_cpu_offload()
            install_cpu_offload()
        config = self._get_model_config()
        if (
            not config.bf16
            or config.fp32_residual_connection
            or config.pipeline_dtype != torch.bfloat16
        ):
            raise ValueError(
                "Fast SFT requires native BF16 parameters, residuals and pipeline transport"
            )
        if mtp_depth and (
            not self.mtp_enabled or not self.delegate_mtp_loss_mask_to_model
        ):
            raise ValueError(
                "Native repeated MTP and model-owned visual masks are required"
            )
        if not mtp_depth and self.mtp_enabled:
            raise ValueError("MTP computation must be disabled for this SFT run")

    def _validate_lora_parameters(self) -> None:
        parameters = list(self.model.named_parameters())
        trainable = [(name, p) for name, p in parameters if p.requires_grad]
        if not trainable or not all(
            ".adapter." in name
            and "language_model." in name
            and p.dtype == torch.bfloat16
            for name, p in trainable
        ):
            raise ValueError("LoRA SFT must train only BF16 language/MTP adapters")
        mtp_depth = int(self.cfg["megatron_cfg"].get("mtp_num_layers") or 0)
        has_mtp = any(".mtp." in name for name, _ in trainable)
        if mtp_depth and not has_mtp:
            raise ValueError("LoRA SFT must adapt the repeated MTP layer")
        if not mtp_depth and has_mtp:
            raise ValueError("MTP adapters must not train when MTP is disabled")
        folder = Path(os.environ["BLENDER_RUN_ROOT"]) / "lora_validation"
        folder.mkdir(exist_ok=True)
        (folder / f"rank_{self.rank}.json").write_text(
            json.dumps(
                dict(
                    passed=True,
                    rank=self.rank,
                    trainable_parameters=sum(p.numel() for _, p in trainable),
                    frozen_parameters=sum(
                        p.numel() for _, p in parameters if not p.requires_grad
                    ),
                    adapters=[name for name, _ in trainable],
                    peft=self.cfg["megatron_cfg"]["peft"],
                ),
                default=str,
            )
            + "\n"
        )

    def validate_mtp_model(self) -> dict[str, Any]:
        from mtp_runtime import validate_model

        if not self.mtp_enabled:
            if any(".mtp." in name for name, _ in self.model.named_parameters()):
                raise ValueError("Disabled MTP must not allocate training parameters")
            return dict(
                passed=True, rank=self.rank, owns_mtp=False, prediction_depths=0
            )
        return validate_model(self)

    def validate_nll(self) -> dict[str, Any]:
        from efficient_nll import validate
        from megatron.core import parallel_state

        group = parallel_state.get_tensor_model_parallel_group()
        return validate(group, dist.get_rank(group), dist.get_world_size(group))

    def train(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        from mtp_runtime import clear_step, collect_after_step, prepare_step

        data = kwargs.get("data", args[0] if args else None)
        began = time.perf_counter()
        self.vision_cache.materialize(data)
        materialize_seconds = time.perf_counter() - began
        if self.mtp_enabled:
            prepare_step(self, data)
        torch.cuda.reset_peak_memory_stats()
        try:
            result = super().train(*args, **kwargs)
            if self.mtp_enabled:
                collect_after_step(self)
            step = self.scheduler.num_steps // self.cfg["train_global_batch_size"]
            # Return small timing records with the existing RPC. Opening a shared
            # performance file on every rank can stall the next collective.
            result["sft_performance"] = dict(
                rank=self.rank,
                step=step,
                vision_materialize_seconds=materialize_seconds,
                worker_seconds=time.perf_counter() - began,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                total_device_bytes=torch.cuda.get_device_properties(0).total_memory,
            )
            return result
        finally:
            if self.mtp_enabled:
                clear_step(self)
