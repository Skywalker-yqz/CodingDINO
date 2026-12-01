"""Opt-in read-only layer boundaries for a frozen failed request.

Never used by the production actor. Traced logprobs must also match the
uninstrumented control before these fingerprints are used for localization.
"""
import os
import re
from pathlib import Path

import numpy as np
import torch

from img2blender.rl.sc.worker import PartialRefitWorker
from img2blender.rl.sdk22.shared.alignment_trace_ops import fingerprint_rows, capture_rows
from img2blender.rl.sdk22.serving.alignment_tensor_capture import copy_tensor_rows
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

STATE = None


class State:
    def __init__(self):
        self.ids = torch.full((2048,), -1, device='cuda', dtype=torch.int64)
        self.selected = torch.tensor([0, 1, 63, 127, 128, 256, 7375, 7376, 7503],
                                     device='cuda', dtype=torch.int64)
        self.entries = {}
        self.components = {}
        self.target = None

    def add(self, layer, width):
        row = dict(digest=torch.full((8192, 3), -1, device='cuda', dtype=torch.int64),
                   selected=torch.full((len(self.selected), width), float('nan'),
                                       device='cuda', dtype=torch.bfloat16))
        self.entries[layer] = row
        return row


_init = Qwen3_5DecoderLayer.__init__


def init(self, *args, **kwargs):
    global STATE
    _init(self, *args, **kwargs)
    if STATE is None:
        STATE = State()
    entry = STATE.add(self.layer_idx, self.input_layernorm.weight.numel())

    def after_norm(module, inputs, output):
        # This is the already materialized residual, not an extra addition
        # that could alter the production arithmetic or rounding boundary.
        x = output[1] if isinstance(output, tuple) else inputs[0]
        fingerprint_rows(x, STATE.ids, entry['digest'])
        capture_rows(x, STATE.ids, STATE.selected, entry['selected'])

    self.input_layernorm.register_forward_hook(after_norm)
    if self.layer_idx == 0 and os.environ.get('BLENDER_FAILED_COMPONENTS') == '1':
        m = self.linear_attn
        hk, hv = m.num_k_heads // m.tp_size, m.num_v_heads // m.tp_size
        for name, width, dtype in [('q',hk*m.head_k_dim,torch.bfloat16),
                                   ('k',hk*m.head_k_dim,torch.bfloat16),
                                   ('raw_q',hk*m.head_k_dim,torch.bfloat16),
                                   ('raw_k',hk*m.head_k_dim,torch.bfloat16),
                                   ('v',hv*m.head_v_dim,torch.bfloat16),
                                   ('g',hv,torch.float32),('beta',hv,torch.bfloat16),
                                   ('core_output',hv*m.head_v_dim,torch.bfloat16)]:
            STATE.components[name] = torch.full((8192,width),float('nan'),device='cuda',dtype=dtype)
        m._failed_components = True


Qwen3_5DecoderLayer.__init__ = init
_prepare = GPUModelRunner._prepare_inputs


def prepare(self, scheduler_output, *args, **kwargs):
    result = _prepare(self, scheduler_output, *args, **kwargs)
    if STATE is not None and STATE.target is not None:
        ids = np.full(2048, -1, dtype=np.int64)
        cursor = 0
        for i, rid in enumerate(self.input_batch.req_ids):
            count = int(scheduler_output.num_scheduled_tokens.get(rid, 0))
            if rid == STATE.target or re.fullmatch(re.escape(STATE.target) + r'-[0-9a-f]{8}', rid):
                start = int(self.input_batch.num_computed_tokens_cpu[i])
                ids[cursor:cursor+count] = np.arange(start, start+count)
            cursor += count
        assert cursor == scheduler_output.total_num_scheduled_tokens <= len(ids)
        STATE.ids.copy_(torch.from_numpy(ids))
    return result


GPUModelRunner._prepare_inputs = prepare

from img2blender.rl.sdk22.serving import gdn_contract as gdn
_prep = gdn.model.fused_post_conv_prep
_core = gdn.model.QwenGatedDeltaNetAttention._forward_core


def record_components(values):
    if STATE is not None and getattr(gdn.ACTIVE, '_failed_components', False):
        for name, value in zip(('q','k','v','g','beta'), values, strict=True):
            dest = STATE.components[name]
            copy_tensor_rows(value.reshape(-1,dest.shape[1]),STATE.ids,dest)


def prep(*args, **kwargs):
    if STATE is not None and getattr(gdn.ACTIVE, '_failed_components', False):
        conv = args[0] if args else kwargs['conv_output']
        q,k,_ = gdn.ACTIVE.rearrange_mixed_qkv(conv)
        for name,value in [('raw_q',q),('raw_k',k)]:
            dest = STATE.components[name]
            copy_tensor_rows(value.reshape(-1,dest.shape[1]),STATE.ids,dest)
    values = _prep(*args, **kwargs)
    record_components(values)
    return values


def core(self, mixed_qkv, b, a, core_attn_out):
    result = _core(self,mixed_qkv,b,a,core_attn_out)
    if STATE is not None and getattr(self,'_failed_components',False):
        dest = STATE.components['core_output']
        copy_tensor_rows(core_attn_out.reshape(-1,dest.shape[1]),STATE.ids,dest)
    return result


gdn.model.fused_post_conv_prep = prep
gdn.model.QwenGatedDeltaNetAttention._forward_core = core


class FailedTraceWorker(PartialRefitWorker):
    def start_failed_trace(self, request):
        assert STATE is not None
        STATE.ids.fill_(-1)
        for row in STATE.entries.values():
            row['digest'].fill_(-1)
            row['selected'].fill_(float('nan'))
        for tensor in STATE.components.values():
            tensor.fill_(float('nan'))
        torch.cuda.synchronize()
        STATE.target = request
        return dict(layers=len(STATE.entries), selected=STATE.selected.cpu().tolist())

    def save_failed_trace(self):
        from vllm.distributed import get_tensor_model_parallel_rank
        rank = get_tensor_model_parallel_rank()
        out = Path(os.environ['BLENDER_RUN_ROOT']) / 'layer_trace'
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(tp=rank, selected_ids=STATE.selected.cpu(),
                        layers={i: {k: t.cpu() for k, t in row.items()}
                                for i, row in STATE.entries.items()}), out / f'rollout_{rank}.pt')
        if STATE.components:
            torch.save(dict(tp=rank,tensors={k:v.cpu() for k,v in STATE.components.items()}),
                       out/f'rollout_components_{rank}.pt')
        return dict(path=str(out / f'rollout_{rank}.pt'))
