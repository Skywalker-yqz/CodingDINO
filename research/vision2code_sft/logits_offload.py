# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU storage for native TP logprobs; reload logits by chunk in backward."""

from typing import Any

import torch

from nemo_rl.distributed import model_utils

G_NATIVE_LOGPROB = model_utils.ChunkedDistributedLogprob


class CpuOffloadedChunkedDistributedLogprob(torch.autograd.Function):
    """Preserve native logprob arithmetic and TP collectives with CPU storage."""

    @staticmethod
    def forward(
        ctx: Any,
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        vocab_start_index: int,
        vocab_end_index: int,
        chunk_size: int,
        tp_group: torch.distributed.ProcessGroup,
        inference_only: bool = False,
    ) -> torch.Tensor:
        if chunk_size <= 0:
            raise ValueError("Logits CPU offload requires a positive chunk size")
        log_probs = G_NATIVE_LOGPROB.forward(
            ctx,
            vocab_parallel_logits,
            target,
            vocab_start_index,
            vocab_end_index,
            chunk_size,
            tp_group,
            inference_only=True,
        )
        if not inference_only:
            target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
            masked_target = target - vocab_start_index
            masked_target[target_mask] = 0
            host_logits = torch.empty_like(
                vocab_parallel_logits, device="cpu", pin_memory=True
            )
            host_logits.copy_(vocab_parallel_logits)
            ctx.save_for_backward(host_logits, target_mask, masked_target)
            ctx.chunk_size = chunk_size
            ctx.tp_group = tp_group
        return log_probs

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None, None, None, None]:
        grad_output = grad_outputs[0]
        host_logits, target_mask, masked_target = ctx.saved_tensors
        grad_input = torch.zeros_like(host_logits, device=grad_output.device)
        vocab_size = host_logits.shape[-1]
        for start in range(0, host_logits.shape[1], ctx.chunk_size):
            end = min(host_logits.shape[1], start + ctx.chunk_size)
            logits = (
                host_logits[:, start:end, :]
                .to(device=grad_output.device, non_blocking=True)
                .float()
            )
            softmax_output = model_utils._compute_distributed_log_softmax(
                logits,
                group=ctx.tp_group,
            ).exp()
            is_chosen = (~target_mask[:, start:end]).unsqueeze(-1) * (
                torch.nn.functional.one_hot(
                    masked_target[:, start:end], num_classes=vocab_size
                )
            )
            chunk_grad = is_chosen.float().sub_(softmax_output)
            chunk_grad.mul_(grad_output[:, start:end].unsqueeze(-1))
            grad_input[:, start:end, :].copy_(chunk_grad)
            del logits, softmax_output, is_chosen, chunk_grad
        return grad_input, None, None, None, None, None, None


def install_logits_cpu_offload() -> None:
    """Install in an isolated learner process after configuration validation."""
    if model_utils.ChunkedDistributedLogprob not in {
        G_NATIVE_LOGPROB,
        CpuOffloadedChunkedDistributedLogprob,
    }:
        raise ValueError("Another chunked logprob implementation is already installed")
    model_utils.ChunkedDistributedLogprob = CpuOffloadedChunkedDistributedLogprob
