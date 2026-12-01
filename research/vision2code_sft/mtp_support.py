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

"""Run-local native MTP adapter: bounded logits and global token weighting.

Keep the native repeated MTP block, label/mask rolls, auto-scaler and metrics.
Only the output projection/loss storage and its DP/CP denominator are adapted.
"""
import hashlib
import inspect
import os
import textwrap

ORIGINAL = None
CONTRACT = None


def _counts_ratio(original, rolled, group, config=None, depth=None):
    import torch
    import torch.distributed as dist
    full = getattr(config, '_v2c_global_mtp_counts', None)
    if full is not None:
        return full[0] / full[depth+1].clamp(min=1)
    counts = torch.stack((original.detach(), rolled.detach())).float()
    if group is None:
        from megatron.core import parallel_state
        group = parallel_state.get_data_parallel_group(with_context_parallel=True)
    dist.all_reduce(counts, group=group)
    return counts[0] / counts[1].clamp(min=1)


def _bounded_projection_loss(hidden, output_layer, weight, targets, group,
                             scale_logits_fn=None):
    import torch
    import torch.distributed as dist
    from torch.utils.checkpoint import checkpoint
    from megatron.core import tensor_parallel
    from megatron.core.tensor_parallel.layers import linear_with_grad_accumulation_and_async_allreduce
    from nemo_rl.distributed.model_utils import _tp_target_logprobs
    if getattr(output_layer, 'bias', None) is not None:
        raise ValueError('Qualified MTP projection is bias-free')
    if getattr(output_layer, 'gather_output', False):
        raise ValueError('Qualified MTP projection requires vocabulary sharding')
    weight = output_layer.weight if weight is None else weight
    if getattr(output_layer, 'sequence_parallel', False):
        full_hidden = tensor_parallel.gather_from_sequence_parallel_region(hidden, group=group)
    else:
        full_hidden = tensor_parallel.copy_to_tensor_model_parallel_region(hidden, group=group)
    assert full_hidden.shape[:2] == (targets.shape[1], targets.shape[0])
    rank = dist.get_rank(group); vocab = weight.shape[0]
    fusion = bool(getattr(output_layer, 'gradient_accumulation_fusion', False)) and weight.requires_grad
    chunk = int(os.environ.get('V2C_MTP_LOGIT_CHUNK', '1024'))
    def calculate(h, w, y):
        # Reentrant checkpoint detaches input tensors and drops Python attrs.
        # Retain the real fused FP32 accumulation buffer on its detached view.
        if fusion and w is not weight:
            w.main_grad = weight.main_grad
        # Native fused FP32 weight-gradient accumulation is retained. This call
        # performs no extra TP reduction; gather/copy's backward owns it once.
        logits = linear_with_grad_accumulation_and_async_allreduce(
            h, w, None, fusion, False, False,
            grad_output_buffer=None, wgrad_deferral_limit=0, tp_group=group)
        if scale_logits_fn is not None:
            logits = scale_logits_fn(logits)
        lp = _tp_target_logprobs(logits.transpose(0, 1).contiguous(), y,
            vocab_start_index=rank*vocab, vocab_end_index=(rank+1)*vocab,
            tp_group=group, chunk_size=chunk)
        with torch.no_grad():
            maximum, pred = logits.max(dim=-1)
            global_max = maximum.clone(); dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=group)
            pred = pred + rank*vocab
            pred = torch.where(maximum == global_max, pred, torch.full_like(pred, 2**62))
            dist.all_reduce(pred, op=dist.ReduceOp.MIN, group=group)
        return -lp, pred.transpose(0, 1)
    losses = []; predictions = []
    for start in range(0, full_hidden.shape[0], chunk):
        end = min(start+chunk, full_hidden.shape[0])
        if torch.is_grad_enabled() and (full_hidden.requires_grad or weight.requires_grad):
            loss, pred = checkpoint(calculate, full_hidden[start:end], weight,
                targets[:, start:end], use_reentrant=True, preserve_rng_state=False)
        else:
            loss, pred = calculate(full_hidden[start:end], weight, targets[:, start:end])
        losses.append(loss); predictions.append(pred)
    return torch.cat(losses, dim=1), torch.cat(predictions, dim=1)


def install():
    global ORIGINAL, CONTRACT
    if CONTRACT is not None:
        return CONTRACT
    import megatron.core.transformer.multi_token_prediction as native
    import megatron.core.models.gpt.gpt_model as gpt
    ORIGINAL = native.process_mtp_loss
    source = textwrap.dedent(inspect.getsource(ORIGINAL))
    begin = source.index('        mtp_logits, _ = output_layer(')
    end = source.index('        mtp_labels, _ = roll_tensor(', begin)
    patched = source[:begin] + source[end:]
    old = '        mtp_loss = compute_language_model_loss(mtp_labels, mtp_logits)'
    assert patched.count(old) == 1
    patched = patched.replace(old, '''        mtp_loss, mtp_predictions = _v2c_bounded_projection_loss(
            hidden_states_list[mtp_layer_number + 1], output_layer, output_weight,
            mtp_labels, tp_group, scale_logits_fn)''')
    begin = patched.index('            correct, total = _compute_mtp_acceptance_counts(')
    end = patched.index('\n\n            if metric_avg_group is None:', begin)
    patched = patched[:begin] + '''            valid = layer_loss_mask.to(dtype=torch.bool)
            correct = ((mtp_predictions == mtp_labels) & valid).sum()
            total = valid.sum()''' + patched[end:]
    old = 'mtp_loss_scale * mtp_loss * (original_num_tokens / num_tokens_safe)'
    assert patched.count(old) == 1
    patched = patched.replace(old, 'mtp_loss_scale * mtp_loss * _v2c_counts_ratio(original_num_tokens, num_tokens, metric_avg_group, config, mtp_layer_number)')
    scope = dict(ORIGINAL.__globals__, _v2c_bounded_projection_loss=_bounded_projection_loss,
        _v2c_counts_ratio=_counts_ratio)
    exec(compile(patched, __file__+':native_process_mtp_loss', 'exec'), scope)
    replacement = scope['process_mtp_loss']
    native.process_mtp_loss = replacement
    gpt.process_mtp_loss = replacement
    # VL text model imports the utility at module scope in some versions.
    import sys
    patched_modules = []
    for name, module in list(sys.modules.items()):
        if name.startswith('megatron.') and getattr(module, 'process_mtp_loss', None) is ORIGINAL:
            module.process_mtp_loss = replacement; patched_modules.append(name)
    CONTRACT = dict(upstream_sha256=hashlib.sha256(source.encode()).hexdigest(),
        source_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest(),
        depth=3, physical_mtp_layers=1, shared_pretrained_layer=True,
        loss_weight=0.1, weight_divided_by_depth=True,
        logit_chunk=int(os.environ.get('V2C_MTP_LOGIT_CHUNK', '1024')),
        fp32_weight_gradient_accumulation='native fused linear when enabled',
        normalization='global-batch valid targets at each depth, summed over DP; CP-local counts fallback for standalone validation',
        native_label_mask_and_media_roll=True, patched_modules=patched_modules)
    return CONTRACT
