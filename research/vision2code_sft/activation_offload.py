# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Store language checkpoint inputs on CPU without changing recomputation."""

from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

import torch

P = ParamSpec("P")
R = TypeVar("R")


def offload_saved_inputs(forward: Callable[P, R]) -> Callable[P, R]:
    """Move tensors saved by an existing checkpoint call to pinned CPU memory."""

    @wraps(forward)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        if not torch.is_grad_enabled():
            return forward(*args, **kwargs)
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            return forward(*args, **kwargs)

    return wrapped


def install_checkpoint_input_offload(model: torch.nn.Module) -> int:
    """Wrap native Qwen language checkpoints, preserving their schedule and math."""
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import (
        Qwen3VLTransformerBlock,
    )

    blocks = [
        module
        for module in model.modules()
        if isinstance(module, Qwen3VLTransformerBlock)
    ]
    if not blocks:
        raise ValueError("Checkpoint input offload requires a Qwen language block")
    for block in blocks:
        config = block.config
        if (
            config.recompute_granularity != "full"
            or config.recompute_method != "uniform"
            or config.recompute_num_layers != 1
        ):
            raise ValueError("Checkpoint input offload requires full/uniform/group1")
        if config.fp8 or config.fp4 or config.cuda_graph_impl != "none":
            raise ValueError(
                "Checkpoint input offload requires unquantized eager training"
            )
        if config.cpu_offloading or config.fine_grained_activation_offloading:
            raise ValueError(
                "Checkpoint input offload cannot nest another activation offloader"
            )
        if "_checkpointed_forward" in block.__dict__:
            raise ValueError("Qwen language checkpoint method is already overridden")
    for block in blocks:
        block._checkpointed_forward = offload_saved_inputs(block._checkpointed_forward)
    return len(blocks)
