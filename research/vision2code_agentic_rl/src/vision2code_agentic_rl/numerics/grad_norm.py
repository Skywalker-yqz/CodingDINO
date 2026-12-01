# SPDX-License-Identifier: Apache-2.0
"""Keep TE's typed gradient-clipping kernels homogeneous with an FP32 head."""

import torch


def install_grouped_grad_clipping():
    from megatron.core.optimizer import clip_grads

    original = clip_grads.multi_tensor_applier
    if getattr(original, "_svg_grouped", False):
        return

    def apply(op, overflow, tensor_lists, *args):
        if not tensor_lists or not tensor_lists[0]:
            return original(op, overflow, tensor_lists, *args)
        count = len(tensor_lists[0])
        if any(len(tensors) != count for tensors in tensor_lists):
            raise ValueError("Gradient clipping tensor lists have different lengths")
        groups = {}
        for index in range(count):
            key = tuple(
                (tensors[index].device, tensors[index].dtype)
                for tensors in tensor_lists
            )
            groups.setdefault(key, []).append(index)
        if len(groups) == 1:
            return original(op, overflow, tensor_lists, *args)
        if op is clip_grads.l2_norm_impl:
            if args != (False,):
                raise ValueError("Grouped clipping supports aggregate L2 norm only")
        elif op not in (
            clip_grads.multi_tensor_scale_impl,
            clip_grads.multi_tensor_scale_tensor_impl,
        ):
            raise ValueError("Unsupported mixed-dtype clipping operation")
        results = [
            original(
                op,
                overflow,
                [[tensors[i] for i in indices] for tensors in tensor_lists],
                *args,
            )
            for indices in groups.values()
        ]
        if op is clip_grads.l2_norm_impl:
            total = torch.stack([result[0].float() for result in results])
            return total.square().sum(0).sqrt(), results[0][1]
        return results[-1]

    apply._svg_grouped = True
    clip_grads.multi_tensor_applier = apply
