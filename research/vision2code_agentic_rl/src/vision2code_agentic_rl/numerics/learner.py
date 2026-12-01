# SPDX-License-Identifier: Apache-2.0
"""BF16 learner arithmetic shared with the compiled rollout implementation."""

import inspect
import os
import textwrap

import torch

from vision2code_agentic_rl.numerics.cp_attention import install as install_cp_attention
from vision2code_agentic_rl.numerics.fla import install_fla_math
from vision2code_agentic_rl.numerics.grad_norm import install_grouped_grad_clipping
from vision2code_agentic_rl.numerics.linear import install_te
from vision2code_agentic_rl.numerics.vision_grad import connect_empty_vision


def _visual_layout_ids(
    input_ids, image_token_id, video_token_id, vision_start_token_id
):
    """Exclude sampled special tokens from media layout, retaining their embeddings."""
    positions = torch.arange(input_ids.shape[-1], device=input_ids.device).expand_as(
        input_ids
    )
    media = (input_ids == image_token_id) | (input_ids == video_token_id)
    valid = torch.zeros_like(media)
    # Both supported Qwen tokenizers place vision_end immediately after vision_start.
    vision_end_token_id = vision_start_token_id + 1
    for token_id in (image_token_id, video_token_id):
        matching = input_ids == token_id
        left = torch.where(~matching, positions, 0).cummax(dim=-1).values
        right = (
            torch.where(~matching, positions, input_ids.shape[-1] - 1)
            .flip([-1])
            .cummin(dim=-1)
            .values.flip([-1])
        )
        valid |= (
            matching
            & (input_ids.gather(-1, left) == vision_start_token_id)
            & (input_ids.gather(-1, right) == vision_end_token_id)
        )
    starts = torch.nn.functional.pad(valid[..., 1:], (0, 1))
    ends = torch.nn.functional.pad(valid[..., :-1], (1, 0))
    orphan = (
        (media & ~valid)
        | ((input_ids == vision_start_token_id) & ~starts)
        | ((input_ids == vision_end_token_id) & ~ends)
    )
    return input_ids.masked_fill(orphan, -1)


def install_learner_math():
    """Configure matched kernels and a BF16 head before optimizer construction."""
    install_fla_math(backward=True)
    install_grouped_grad_clipping()
    from vision2code_agentic_rl.numerics.decoder_attention import (
        install_learner as install_decoder_attention,
    )

    decoder = os.environ.get("SVG_LEARNER_DECODER_ATTENTION", "matched_128k")
    if decoder not in {"matched_128k", "native_fa2"}:
        raise ValueError(f"Unknown learner decoder attention: {decoder}")
    # RL keeps its numerically matched 128K learner/rollout path. SFT has no
    # rollout logprob comparison and can use native FA2 for full longer traces.
    # Select before CP captures the varlen forward/backward functions.
    if decoder == "matched_128k":
        install_decoder_attention()
    install_cp_attention()
    torch.set_float32_matmul_precision("highest")
    from megatron.core.transformer.module import Float16Module
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import model as vl_model

    if not getattr(Float16Module.__init__, "_svg_aligned", False):
        original_init = Float16Module.__init__

        def initialize(wrapper, config, module):
            original_init(wrapper, config, module)
            for name, layer in wrapper.module.named_modules():
                if not (
                    name.endswith("output_layer")
                    and type(layer).__name__ == "ColumnParallelLinear"
                ):
                    continue
                if layer.weight.dtype != torch.bfloat16:
                    raise ValueError("Aligned learner requires BF16 backbone weights")
                layer.output_dtype = torch.bfloat16

                def cast_head_input(_layer, args, kwargs):
                    if kwargs.get("weight") is not None:
                        raise ValueError("Aligned BF16 head requires untied weights")
                    return (args[0].to(torch.bfloat16), *args[1:]), kwargs

                layer.register_forward_pre_hook(cast_head_input, with_kwargs=True)

        initialize._svg_aligned = True
        Float16Module.__init__ = initialize

    if not getattr(vl_model, "_svg_aligned", False):
        assignment = "combined_embeddings[vision_mask] = vision_embeds"
        classes = [
            cls
            for cls in vars(vl_model).values()
            if isinstance(cls, type)
            and cls.__module__ == vl_model.__name__
            and assignment in inspect.getsource(cls)
        ]
        if len(classes) != 1:
            raise RuntimeError("Qwen visual embedding implementation changed")
        cls = classes[0]
        source = textwrap.dedent(inspect.getsource(cls.forward))
        if source.count(assignment) != 1:
            raise RuntimeError("Qwen visual embedding assignment changed")
        source = source.replace(
            assignment, assignment + ".to(combined_embeddings.dtype)"
        )
        empty_branch = "deepstack_feature_lists = []"
        empty_lines = [line for line in source.splitlines() if line.strip() == empty_branch]
        if len(empty_lines) != 1:
            raise RuntimeError("Qwen empty visual shard implementation changed")
        empty_line = empty_lines[0]
        empty_indent = empty_line[:len(empty_line) - len(empty_line.lstrip())]
        source = source.replace(
            empty_line,
            empty_indent
            + "vision_embeds = _svg_connect_empty_vision(vision_embeds, self.vision_model)\n"
            + empty_line,
            1,
        )
        original_reorganize = vl_model.reorganize_inputs
        original_rope = vl_model.get_rope_index

        def reorganize(vision_start_token_id, **kwargs):
            kwargs["input_ids"] = _visual_layout_ids(
                kwargs["input_ids"],
                kwargs["image_token_id"],
                kwargs["video_token_id"],
                vision_start_token_id,
            )
            return original_reorganize(**kwargs)

        def rope(merge, image, video, start, input_ids, **kwargs):
            return original_rope(
                merge,
                image,
                video,
                start,
                _visual_layout_ids(input_ids, image, video, start),
                **kwargs,
            )

        source = source.replace(
            "reorganize_inputs(", "_svg_reorganize_inputs(self.vision_start_token_id, "
        )
        namespace = dict(cls.forward.__globals__)
        namespace.update(
            _svg_reorganize_inputs=reorganize,
            get_rope_index=rope,
            _svg_connect_empty_vision=connect_empty_vision,
        )
        exec(compile(source, "<svg_visual_embedding_cast>", "exec"), namespace)
        cls.forward = namespace["forward"]

        original_vision_config = vl_model.get_vision_model_config

        def vision_config(hf_config, megatron_config=None):
            result = original_vision_config(hf_config, megatron_config)
            # Bridge's empty CP image-shard path reads the HF config directly.
            # Qwen3.5 omits deepstack; reuse the converter's canonical empty list.
            if not hasattr(hf_config, "deepstack_visual_indexes"):
                hf_config.deepstack_visual_indexes = list(
                    result.deepstack_visual_indexes
                )
            result.attention_backend = megatron_config.attention_backend
            result.flash_attention_version = megatron_config.flash_attention_version
            return result

        vl_model.get_vision_model_config = vision_config
        vl_model._svg_aligned = True
    return install_te()


def configure_learner_model(model):
    """Use BF16 GDN matrices with FP32 accumulated and cached recurrence states."""
    from megatron.core.utils import ensure_params_ready

    count = 0
    for module in model.modules():
        if (
            type(module).__name__ == "Qwen3VLModel"
            and module.config.context_parallel_size > 1
            and module.config.vision_dp_when_cp
            and module.vision_model is not None
            and not getattr(module, "_svg_vision_params_ready", False)
        ):
            # Empty image shards skip the vision module's parameter-gather hooks.
            # Publish its buckets on every CP rank before taking that branch.
            def publish_vision_params(
                layer: torch.nn.Module, _args: tuple[object, ...]
            ) -> None:
                ensure_params_ready(layer.vision_model.parameters())

            module.register_forward_pre_hook(publish_vision_params)
            module._svg_vision_params_ready = True
        if type(module).__name__ != "GatedDeltaNet":
            continue
        if getattr(module, "_svg_aligned", False):
            continue
        original = module.gated_delta_rule

        def recurrence(*args, _original=original, **kwargs):
            if args:
                raise TypeError("Qwen GDN must pass named recurrence inputs")
            dtype = kwargs["q"].dtype
            inputs = dict(kwargs)
            for name in ("q", "k", "v"):
                inputs[name] = inputs[name].to(torch.bfloat16)
            output, state = _original(**inputs)
            return output.to(dtype), state

        module.gated_delta_rule = recurrence
        module._svg_aligned = True
        count += 1
    return count
