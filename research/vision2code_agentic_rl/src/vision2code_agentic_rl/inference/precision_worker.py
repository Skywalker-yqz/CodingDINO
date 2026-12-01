# SPDX-License-Identifier: Apache-2.0
"""Compiled BF16 rollout with matched vision, GDN, TP sums and a BF16 head."""

from vision2code_agentic_rl.inference.aligned_worker import AlignedWorker


class PrecisionWorker(AlignedWorker):
    def __init__(self, *args, **kwargs):
        import torch
        from torch.nn import functional as F
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        from vision2code_agentic_rl.numerics.decoder_attention import install_rollout
        from vision2code_agentic_rl.inference.grammar_logprobs import install_raw_grammar_logprobs

        install_rollout()
        torch.set_float32_matmul_precision("highest")
        self.head_mode = "head_bf16"

        def bf16_head(processor, lm_head, hidden_states, embedding_bias):
            assert lm_head.weight.dtype == torch.bfloat16
            return F.linear(
                hidden_states.to(torch.bfloat16),
                lm_head.weight,
                embedding_bias.to(torch.bfloat16)
                if embedding_bias is not None
                else None,
            )

        LogitsProcessor._apply_head = bf16_head
        from vllm.distributed.parallel_state import GroupCoordinator

        original = GroupCoordinator.all_reduce
        from vision2code_agentic_rl.numerics.tp_sum import tp4_sum

        def fp32_sum(group, x):
            if x.dtype == torch.bfloat16 and group.world_size == 4:
                return tp4_sum(x, group.unique_name)
            return (
                original(group, x.double()).to(x.dtype)
                if x.dtype in (torch.bfloat16, torch.float16)
                else original(group, x)
            )

        GroupCoordinator.all_reduce = fp32_sum
        from vision2code_agentic_rl.numerics.vision import install_block_forward

        install_block_forward()
        super().__init__(*args, **kwargs)
        # Keep the MTP token broadcast inside our raw-logprob reporting wrapper.
        install_raw_grammar_logprobs()
        if self.vllm_config.attention_config.flash_attn_version != 4:
            raise ValueError("Aligned decoder requires fixed-partition FA4")
        from vision2code_agentic_rl.numerics.fla import install_fla_math

        self.locked_gdr_configs = install_fla_math()
        from vision2code_agentic_rl.inference.gdn_transition import enable_gdn_transition_fix

        enable_gdn_transition_fix()
        import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn

        from vision2code_agentic_rl.numerics.conv1d import (
            causal_conv1d_fn,
            causal_conv1d_update,
        )
        from vision2code_agentic_rl.numerics.gdn_prep import fused_post_conv_prep

        gdn.fused_post_conv_prep = fused_post_conv_prep
        import vllm.vllm_flash_attn.layers.rotary as vision_rotary

        from vision2code_agentic_rl.numerics.vision_rope import apply_rotary

        vision_rotary.apply_rotary = apply_rotary
        gdn.causal_conv1d_fn = causal_conv1d_fn
        gdn.causal_conv1d_update = causal_conv1d_update
        import vllm.model_executor.models.qwen3_next as qwen

        from vision2code_agentic_rl.numerics.mrope import (
            opaque_qk_rope as fused_qk_rmsnorm_rope_gate,
        )

        def opaque_wrapper(
            q_gate,
            k,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            eps,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            mrope_section=None,
            norm_beta=0.0,
        ):
            return fused_qk_rmsnorm_rope_gate(
                q_gate,
                k,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                eps,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                list(mrope_section or []),
                norm_beta,
            )

        qwen.fused_qk_rmsnorm_rope_gate = opaque_wrapper

        from vision2code_agentic_rl.numerics.gdn_replay import install

        install()

    def load_model(self, *args, **kwargs):
        import torch

        result = super().load_model(*args, **kwargs)
        models = [self.model_runner.model]
        drafter = getattr(self.model_runner, "drafter", None)
        if drafter is not None and hasattr(drafter, "model"):
            models.append(drafter.model)
        heads = []
        for model in models:
            for name, module in model.named_modules():
                if name.endswith("lm_head") and hasattr(module, "weight"):
                    assert module.weight.dtype == torch.bfloat16
                    heads.append(name)
        assert heads
        self.head_modules = heads
        self.align_modules()
        from vision2code_agentic_rl.numerics.te_norm import install

        self.aligned_counts["te_vision_norms"] = install(self.model_runner.model.visual)
        from vision2code_agentic_rl.numerics.linear import install_vllm

        self.aligned_counts["common_gemm"] = install_vllm(models)
        return result

    def align_modules(self):
        from types import MethodType

        import torch
        from vllm.model_executor.layers.layernorm import GemmaRMSNorm
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
        from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

        from vision2code_agentic_rl.numerics.gdn_norm import forward as matched_norm
        from vision2code_agentic_rl.numerics.rmsnorm import forward
        from vision2code_agentic_rl.numerics.vision_position import interpolate

        models = [self.model_runner.model]
        drafter = getattr(self.model_runner, "drafter", None)
        if drafter is not None and hasattr(drafter, "model"):
            models.append(drafter.model)
        self.aligned_counts = {
            "residual_norm": 0,
            "gdn_norm": 0,
            "fused_qknorm_rope": 0,
        }
        for model in models:
            for name, module in model.named_modules():
                if getattr(module, "use_fused_qk_norm_rope_gate", False):
                    self.aligned_counts["fused_qknorm_rope"] += 1
                if isinstance(module, GemmaRMSNorm):
                    module._forward_method = MethodType(forward, module)
                    self.aligned_counts["residual_norm"] += 1
                if isinstance(module, QwenGatedDeltaNetAttention):
                    module.enable_packed_recurrent_decode = False
                    assert not module.enable_fused_gdn_decode
                    # Initial HF weights are standard gamma; subsequent aligned
                    # refits send the learner's BF16 zero-centered delta directly.
                    with torch.no_grad():
                        module.norm.weight.sub_(1)
                    module.norm._forward_method = MethodType(matched_norm, module.norm)
                    self.aligned_counts["gdn_norm"] += 1
        visual = self.model_runner.model.visual
        visual.patch_embed.proj.enable_linear = False
        rope = visual.rotary_pos_emb
        with torch.device(rope.cos_sin_cache.device):
            rope.cos_sin_cache = rope._compute_cos_sin_cache().float()
        from vllm.model_executor.layers.attention.mm_encoder_attention import (
            MMEncoderAttention,
        )

        for module in visual.modules():
            if isinstance(module, MMEncoderAttention):
                module._fa_version = 2
            if isinstance(module, ApplyRotaryEmb):
                module.enable_fp32_compute = True

        def position(layer, grid_thw):
            return torch.cat(
                [
                    interpolate(
                        layer.pos_embed.weight,
                        int(t),
                        int(h),
                        int(w),
                        layer.num_grid_per_side,
                        layer.spatial_merge_size,
                        layer.pos_embed.weight.dtype,
                    )
                    for t, h, w in grid_thw
                ]
            )

        visual.fast_pos_embed_interpolate = MethodType(position, visual)

        # Match the learner merger GELU approximation.
        visual.merger.act_fn = torch.nn.GELU(approximate="tanh")
        for merger in visual.deepstack_merger_list:
            merger.act_fn = torch.nn.GELU(approximate="tanh")

        from vision2code_agentic_rl.numerics.vision import align_linears

        self.aligned_counts["vision_linears"] = align_linears(visual)
