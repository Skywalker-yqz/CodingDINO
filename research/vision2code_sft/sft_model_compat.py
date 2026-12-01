# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen structural fixes and cached kernel choices, without RL precision hooks."""

import importlib
import inspect
import os
import textwrap
from typing import Any


def install() -> None:
    """Retain correct CP/media layouts while using native BF16 model arithmetic."""
    # These dependencies belong to the GPU worker, not the data encoder.
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import model as vl_model
    from vision2code_agentic_rl.numerics.cp_attention import install as install_cp_attention
    from vision2code_agentic_rl.numerics.learner import _visual_layout_ids
    from vision2code_agentic_rl.numerics.vision_grad import connect_empty_vision

    install_cp_attention()
    install_kernel_tiles()
    if getattr(vl_model, "_sft_visual_compat", False):
        return
    cls = vl_model.Qwen3VLModel
    source = textwrap.dedent(inspect.getsource(cls.forward))
    assignment = "combined_embeddings[vision_mask] = vision_embeds"
    if source.count(assignment) != 1:
        raise ValueError("Qwen visual embedding implementation changed")
    source = source.replace(assignment, assignment + ".to(combined_embeddings.dtype)")
    empty = [
        line
        for line in source.splitlines()
        if line.strip() == "deepstack_feature_lists = []"
    ]
    if len(empty) != 1:
        raise ValueError("Qwen empty vision branch changed")
    indent = empty[0][: len(empty[0]) - len(empty[0].lstrip())]
    source = source.replace(
        empty[0],
        indent
        + "vision_embeds = _sft_connect_empty(vision_embeds, self.vision_model)\n"
        + empty[0],
        1,
    )
    original_reorganize = vl_model.reorganize_inputs
    original_rope = vl_model.get_rope_index

    def reorganize(vision_start_token_id: int, **kwargs: Any) -> Any:
        kwargs["input_ids"] = _visual_layout_ids(
            kwargs["input_ids"],
            kwargs["image_token_id"],
            kwargs["video_token_id"],
            vision_start_token_id,
        )
        return original_reorganize(**kwargs)

    def rope(
        merge: int, image: int, video: int, start: int, input_ids: Any, **kwargs: Any
    ) -> Any:
        return original_rope(
            merge,
            image,
            video,
            start,
            _visual_layout_ids(input_ids, image, video, start),
            **kwargs,
        )

    source = source.replace(
        "reorganize_inputs(", "_sft_reorganize(self.vision_start_token_id, "
    )
    namespace = dict(
        cls.forward.__globals__,
        _sft_reorganize=reorganize,
        get_rope_index=rope,
        _sft_connect_empty=connect_empty_vision,
    )
    exec(compile(source, "<sft_visual_layout>", "exec"), namespace)
    cls.forward = namespace["forward"]
    original_config = vl_model.get_vision_model_config

    def vision_config(hf_config: Any, megatron_config: Any = None) -> Any:
        config = original_config(hf_config, megatron_config)
        if not hasattr(hf_config, "deepstack_visual_indexes"):
            hf_config.deepstack_visual_indexes = list(config.deepstack_visual_indexes)
        config.attention_backend = megatron_config.attention_backend
        config.flash_attention_version = megatron_config.flash_attention_version
        return config

    vl_model.get_vision_model_config = vision_config
    vl_model._sft_visual_compat = True


def configure_model(model: Any) -> None:
    """Publish vision parameters even on CP ranks with no local images."""
    from megatron.core.utils import ensure_params_ready

    def publish(layer: Any, _args: Any) -> None:
        ensure_params_ready(layer.vision_model.parameters())

    for module in model.modules():
        if (
            type(module).__name__ == "Qwen3VLModel"
            and module.config.context_parallel_size > 1
            and module.config.vision_dp_when_cp
            and module.vision_model is not None
        ):
            module.register_forward_pre_hook(publish)


def install_kernel_tiles() -> None:
    """Reuse supported tile choices without installing FLA precision overrides."""
    from vision2code_agentic_rl.numerics.fla import (
        _BACKWARD_CONFIGS,
        _FORWARD_CONFIGS,
        _configure_l2norm_backward,
    )
    from triton.runtime.autotuner import Autotuner

    os.environ["FLA_TILELANG"] = "0"
    # L2Norm's autotuner otherwise launches 25 candidates during backward,
    # when the longest trajectories already hold their saved activations.
    # This selects an existing native tile without changing its arithmetic.
    _configure_l2norm_backward()
    for module, name, kwargs, warps, stages in _FORWARD_CONFIGS + _BACKWARD_CONFIGS:
        kernel = getattr(importlib.import_module("fla.ops." + module), name)
        while not isinstance(kernel, Autotuner):
            kernel = kernel.fn
        choices = [
            c
            for c in kernel.configs
            if c.kwargs == kwargs and c.num_warps == warps and c.num_stages == stages
        ]
        if len(choices) != 1:
            raise ValueError("Supported FLA tile disappeared: " + name)
        kernel.configs = choices
