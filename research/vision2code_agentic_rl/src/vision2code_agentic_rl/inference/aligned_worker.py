# SPDX-License-Identifier: Apache-2.0
"""Compiled Qwen 27B/TP2 candidate: stable GDN and vision, native decoder MLP."""

import torch

from nemo_rl.models.generation.vllm.mtp_worker import MtpWorker
from vision2code_agentic_rl.inference.aligned_fla import install_aligned_fla
from vision2code_agentic_rl.inference.weight_loading import parallel_weight_loading


def tune_hopper_matmul():
    from vllm.model_executor.determinism import batch_invariant_configs as cfg

    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("Aligned visual worker is qualified only on Hopper")
    # Resolve outside Dynamo; all tiles preserve the qualified K=64 reduction.
    cfg.resolve_tuned_matmul_configs()
    M, S = cfg._MatmulMConfig, cfg._MatmulShapeConfig
    additions = {
        (8192, 5120): S(
            64,
            (
                (1, M(16, 128, 4, 3)),
                (8, M(16, 64, 4, 3)),
                (32, M(32, 64, 4, 3)),
                (128, M(64, 128, 4, 3)),
                (8192, M(128, 256, 8, 3)),
            ),
        ),
        (48, 5120): S(
            64,
            (
                (128, M(16, 64, 4, 3)),
                (8192, M(128, 128, 8, 3)),
            ),
        ),
        (5120, 3072): S(
            64,
            (
                (1, M(16, 128, 4, 3)),
                (8, M(16, 64, 4, 3)),
                (32, M(32, 128, 4, 3)),
                (128, M(64, 128, 4, 3)),
                (8192, M(128, 256, 8, 3)),
            ),
        ),
    }
    cfg._TUNED_MATMUL_CONFIGS_FOR_DEVICE = (
        dict(cfg._TUNED_MATMUL_CONFIGS_FOR_DEVICE or {}) | additions
    )


class AlignedWorker(MtpWorker):
    def __init__(self, *args, **kwargs):
        from vllm import envs

        if not envs.VLLM_ALLREDUCE_USE_SYMM_MEM:
            from vllm.distributed.device_communicators import custom_all_reduce

            # vLLM also initializes optional MNNVL buffers in CustomAllreduce.
            # Honor the symmetric-memory opt-out there, keeping CUDA IPC AR.
            custom_all_reduce.torch_symm_mem = None
        install_aligned_fla()
        tune_hopper_matmul()
        from vllm.model_executor.determinism.batch_invariant import (
            linear_batch_invariant,
        )
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        original = UnquantizedLinearMethod.apply

        def selective_apply(method, layer, x, bias=None):
            if getattr(layer, "aligned_stable_gemm", False):
                return linear_batch_invariant(x, layer.weight, bias)
            return original(method, layer, x, bias)

        # Install before model creation so compiled modules capture this dispatch.
        UnquantizedLinearMethod.apply = selective_apply
        super().__init__(*args, **kwargs)

    def load_model(self, *args, **kwargs):
        with parallel_weight_loading():
            result = super().load_model(*args, **kwargs)
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        selected = 0
        for name, module in self.model_runner.model.named_modules():
            if (".linear_attn." in name or name.startswith("visual.")) and isinstance(
                getattr(module, "quant_method", None), UnquantizedLinearMethod
            ):
                module.aligned_stable_gemm = True
                selected += 1
        if selected != 302:
            raise RuntimeError(
                f"Expected 302 Qwen 27B GDN/vision modules, got {selected}"
            )
        if self.vllm_config.model_config.enforce_eager:
            raise ValueError("Aligned visual worker requires compiled inference")
        return result
