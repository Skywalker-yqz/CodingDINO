"""Isolated native aligned KV/GDN prefix candidate; production is unchanged."""
import json
import os
from pathlib import Path

import torch
from img2blender.rl.sdk22.fa3.optimized_worker import OptimizedWorker
import img2blender.rl.sdk22.serving.gdn_contract as state
from img2blender.rl.sdk22.serving.canonical_request_slots import RequestSlots, Entry
from img2blender.rl.sdk22.serving.canonical_block_state import BlockState
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.triton_utils import tl, triton

ENABLED = os.environ.get('PREFIX_ENABLED') == '1'
PENDING = {}
EVENTS = []


def event(kind, **values):
    EVENTS.append(dict(kind=kind, **values))


class PrefixSlots(RequestSlots):
    def prepare(self, scheduled, finished=(), version=''):
        if self.version is not None and self.version != version:
            raise ValueError('Invalidate request ownership before changing weight version')
        for rid, position in scheduled.items():
            old = None if rid in finished else self.entries.get(rid)
            if position and (old is None or old.version != version or old.position != position):
                # Only native aligned prefix hits/recomputed cached resumes may
                # initialize an orphan. Native metadata will supply all layers.
                if position % 128:
                    raise ValueError(f'Uncommitted prefix boundary: {position}')
                if old is not None and old.slot is not None:
                    self.free.add(old.slot)
                self.entries[rid] = Entry(None, position, version, ('native-prefix', rid))
                PENDING[rid] = position
                event('pending_restore', request=rid, tokens=position, version=version)
        return super().prepare(scheduled, finished=finished, version=version)


@triton.jit
def _mirror(src, dst, indices, slots, D0: tl.constexpr, D1: tl.constexpr,
            D2: tl.constexpr, D3: tl.constexpr, CAP: tl.constexpr, H: tl.constexpr,
            K: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.program_id(0)
    p = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    physical = tl.load(indices + request)
    slot = tl.load(slots + request)
    head = p // (K * V)
    k, v = (p % (K * V)) // V, p % V
    value = tl.load(src + request * H * K * V + p, p < H * K * V, 0)
    tl.store(dst + physical * D0 + head * D1 + v * D2 + k * D3,
             value, (p < H * K * V) & (physical > 0) & (slot < CAP))


def mirror(native, indices, latest, slots):
    assert latest.dtype == native.dtype == torch.float32
    assert latest.is_contiguous() and native.ndim==4
    b, h, k, v = latest.shape
    _mirror[(b, triton.cdiv(h*k*v, 256))](latest, native, indices, slots,
        *native.stride(), CAP=state.ACTIVE._request_blocks.capacity//2,
        H=h, K=k, V=v, BLOCK=256)


if ENABLED:
    def initialize_layer(layer, config):
        assert config.cache_config.enable_prefix_caching
        assert config.cache_config.mamba_cache_mode == 'align'
        assert config.speculative_config is None and not config.model_config.enforce_eager
        capacity = config.scheduler_config.max_num_seqs
        hk, hv = layer.num_k_heads//layer.tp_size, layer.num_v_heads//layer.tp_size
        example = torch.empty((1,hv,layer.head_k_dim,layer.head_v_dim),
                              device=layer.A_log.device,dtype=torch.float32)
        shapes=[(hk,layer.head_k_dim),(hk,layer.head_k_dim),(hv,layer.head_v_dim),(hv,),(hv,)]
        values=[torch.empty((1,1,*shape),device=example.device,
                            dtype=torch.float32 if i==3 else torch.bfloat16)
                for i,shape in enumerate(shapes)]
        layer._request_blocks=BlockState(capacity*2,example,values,state.common_core)
        state.LAYERS[layer.prefix]=layer
    state.initialize_layer=initialize_layer

    # The existing owner table still enforces all ordinary continuations. A
    # native prefix restore is deferred until native CoW/state copying and
    # final GDN metadata construction have both completed, outside Graph.
    def slots_factory(capacity, save, restore, reset):
        def restore_owned(slot, snapshot):
            if isinstance(snapshot, tuple) and snapshot[0] == 'native-prefix':
                reset(slot)
                return
            restore(slot, snapshot)
        return PrefixSlots(capacity, save, restore_owned, reset)
    state.RequestSlots=slots_factory
    original_metadata=GPUModelRunner._build_attention_metadata
    def metadata(self,*args,**kwargs):
        result=original_metadata(self,*args,**kwargs)
        if not PENDING:return result
        assert not torch.cuda.is_current_stream_capturing()
        table=result[0]
        assert isinstance(table,dict), 'Microbatch metadata needs a separate qualification'
        for rid,position in list(PENDING.items()):
            slot=self._request_block_assigned[rid]
            restored=0
            for name,layer in state.LAYERS.items():
                meta=table[name]
                row=meta.request_slots_cpu.index(slot)
                physical=int(meta.non_spec_state_indices_tensor[row].item())
                assert physical>0 and self.requests[rid].num_computed_tokens==position
                if meta.has_initial_state is not None:
                    assert bool(meta.has_initial_state[row].item())
                block=layer._request_blocks
                block.state[slot].copy_(layer.kv_cache[1][physical].transpose(-1,-2))
                assert int(block.count[slot].item())==0
                restored+=1
            assert restored==48
            event('restored_all_layers',request=rid,tokens=position,layers=restored,
                  slot=slot,version=state.VERSION)
            del PENDING[rid]
        return result
    GPUModelRunner._build_attention_metadata=metadata

    # Native align mode may cache a decode boundary too. Keep its SSM page
    # equal to the canonical latest state, using only a layout copy. Conv/KV
    # pages remain managed by vLLM's native CoW and eviction paths.
    def packed_decode(mixed_qkv,a,b,A_log,dt_bias,scale,initial_state,out,
                      ssm_state_indices,use_qk_l2norm_in_kernel=True,**kwargs):
        assert state.ACTIVE is not None and use_qk_l2norm_in_kernel and not kwargs
        assert scale==state.ACTIVE.head_k_dim**-0.5
        q,k,v=state.ACTIVE.rearrange_mixed_qkv(mixed_qkv)
        y,latest=state.decode(q,k,v,a,b,A_log,dt_bias)
        out.copy_(y.squeeze(0).unsqueeze(1))
        meta=state.model.get_forward_context().attn_metadata[state.ACTIVE.prefix]
        mirror(initial_state,ssm_state_indices,latest,meta.request_slots)
    def sigmoid_update(A_log,a,b,dt_bias,q,k,v,initial_state,inplace_final_state,
                       cu_seqlens,ssm_state_indices,use_qk_l2norm_in_kernel=True,**kwargs):
        assert not kwargs and inplace_final_state and use_qk_l2norm_in_kernel
        y,latest=state.decode(q,k,v,a,b,A_log,dt_bias)
        meta=state.model.get_forward_context().attn_metadata[state.ACTIVE.prefix]
        mirror(initial_state,ssm_state_indices,latest,meta.request_slots)
        return y,latest.transpose(-1,-2).contiguous()
    state.model.fused_recurrent_gated_delta_rule_packed_decode=packed_decode
    state.model.fused_sigmoid_gating_delta_rule_update=sigmoid_update


class PrefixWorker(OptimizedWorker):
    def begin_aligned_refit(self, version):
        raise RuntimeError('Prefix refit cache invalidation is not yet qualified; probe only')

    def prefix_audit(self):
        from vllm.distributed import get_tensor_model_parallel_rank
        report=dict(enabled=ENABLED, events=list(EVENTS), pending=dict(PENDING),
            mode=self.vllm_config.cache_config.mamba_cache_mode,
            cache_config=str(self.vllm_config.cache_config), backend=self.backend_audit(),
            scope='experimental full-model native aligned KV/GDN; not production qualified')
        out=Path(os.environ['PROBE_OUT'])
        (out/f'prefix_rank{get_tensor_model_parallel_rank()}.json').write_text(json.dumps(report,indent=2))
        return report

    def reset_prefix_epoch(self, version):
        assert not self.model_runner.requests, 'Drain native requests before version reset'
        assert not PENDING
        # The controller must call AsyncLLM.reset_encoder_cache(), which
        # invalidates BOTH scheduler residency and worker tensor storage.
        # A worker-only clear leaves the scheduler suppressing re-encoding.
        assert not self.model_runner.encoder_cache
        slots=getattr(self.model_runner,'_request_block_slots',None)
        if slots is not None: slots.invalidate_for_weight_update(quiescent=True)
        state.VERSION=f'prefix-probe-version-{version}'
        event('version_reset',version=state.VERSION)
        return dict(version=state.VERSION, weights_changed=False)
