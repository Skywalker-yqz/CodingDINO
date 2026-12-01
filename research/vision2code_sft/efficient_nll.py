# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exact selected-token logprob backward without a dense int64 one-hot.

The native forward, FP32 softmax arithmetic, target ownership, gradient dtype
and final projection are unchanged. No code/token/context truncation.
"""

ORIGINAL = None
NATIVE_FORWARD = None
PROFILE = None


def backward(ctx, *grad_outputs):
    from contextlib import nullcontext

    scope = PROFILE("nll_backward") if PROFILE is not None else nullcontext()
    with scope:
        import torch

        from nemo_rl.distributed.model_utils import _compute_distributed_log_softmax

        grad_output = grad_outputs[0]
        logits, target_mask, masked_target = ctx.saved_tensors
        # Every position is written exactly once in the complete chunk loop.
        result = torch.empty_like(logits, device=grad_output.device)
        for start in range(0, logits.shape[1], ctx.chunk_size):
            end = min(start + ctx.chunk_size, logits.shape[1])
            chunk = logits[:, start:end, :].to(
                device=grad_output.device, dtype=torch.float32, non_blocking=True
            )
            grad = (
                _compute_distributed_log_softmax(chunk, group=ctx.tp_group)
                .exp_()
                .neg_()
            )
            owned = (~target_mask[:, start:end]).to(torch.float32).unsqueeze(-1)
            grad.scatter_add_(-1, masked_target[:, start:end].unsqueeze(-1), owned)
            grad.mul_(grad_output[:, start:end].unsqueeze(-1))
            result[:, start:end, :].copy_(grad)
            del grad, chunk, owned
        return result, None, None, None, None, None, None


def install(profile=None):
    global ORIGINAL, NATIVE_FORWARD, PROFILE
    from nemo_rl.distributed.model_utils import ChunkedDistributedLogprob

    if ORIGINAL is None:
        ORIGINAL = ChunkedDistributedLogprob.backward
        NATIVE_FORWARD = ChunkedDistributedLogprob.forward
        ChunkedDistributedLogprob.backward = staticmethod(backward)
    PROFILE = profile
    return dict(
        native_forward=True,
        fp32_softmax=True,
        native_projection=True,
        dense_int64_one_hot=False,
        full_gradient_dtype="same as native logits",
        all_sequence_positions_preserved=True,
    )


def install_cpu_offload():
    """Use the same sparse gradient after native logits are stored on CPU."""
    from logits_offload import (
        CpuOffloadedChunkedDistributedLogprob,
    )

    from nemo_rl.distributed import model_utils

    if (
        model_utils.ChunkedDistributedLogprob
        is not CpuOffloadedChunkedDistributedLogprob
    ):
        raise ValueError("Install logits CPU offload before its sparse backward")
    CpuOffloadedChunkedDistributedLogprob.backward = staticmethod(backward)


def validate(group, rank, world):
    import torch

    from nemo_rl.distributed.model_utils import ChunkedDistributedLogprob

    if ORIGINAL is None or NATIVE_FORWARD is None:
        raise ValueError("Native reference must be captured before CPU offload")

    class Reference(torch.autograd.Function):
        forward = staticmethod(NATIVE_FORWARD)
        backward = staticmethod(ORIGINAL)

    gen = torch.Generator(device="cuda")
    gen.manual_seed(604 + rank)
    records = []
    for dtype in (torch.bfloat16, torch.float32):
        raw = torch.randn((1, 1027, 128), device="cuda", dtype=dtype, generator=gen)
        target = (torch.arange(1027, device="cuda") % (128 * world)).reshape(1, -1)
        weights = (torch.arange(1027, device="cuda") % 5).float().reshape(1, -1) / 5
        for chunk in (512, 4096):
            left = raw.clone().requires_grad_()
            right = raw.clone().requires_grad_()
            a = Reference.apply(
                left, target, rank * 128, (rank + 1) * 128, chunk, group, False
            )
            b = ChunkedDistributedLogprob.apply(
                right, target, rank * 128, (rank + 1) * 128, chunk, group, False
            )
            (a * weights).sum().backward()
            (b * weights).sum().backward()
            equal_forward = bool(torch.equal(a, b))
            equal_grad = bool(torch.equal(left.grad, right.grad))
            if not (equal_forward and equal_grad):
                raise ValueError(
                    "Sparse one-hot replacement changed native logprob or gradient"
                )
            records.append(
                dict(
                    dtype=str(dtype),
                    chunk=chunk,
                    native_forward_bitwise_equal=equal_forward,
                    native_gradient_bitwise_equal=equal_grad,
                )
            )
    return records
