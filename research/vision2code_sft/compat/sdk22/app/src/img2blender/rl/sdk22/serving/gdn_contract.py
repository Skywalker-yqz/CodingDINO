"""Port the request-owned common-chunk contract to vLLM 0.27's GDN API.

This is an isolated diagnostic. Prefix sharing and MTP remain prohibited;
the conv state stays native. No old vLLM modules or worker chain are loaded.
"""
import torch
from img2blender.rl.sdk22.serving.canonical_block_state import BlockState
from img2blender.rl.sdk22.serving.canonical_request_slots import RequestSlots
from fla.ops.gated_delta_rule import chunk_gated_delta_rule as native_chunk
from fla.modules.l2norm import l2norm
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as model
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

LAYERS = {}
RUNNER = None
ACTIVE = None
VERSION = 'sdk22-canonical-frozen-original-v1'
COUNTERS = dict(prefills=0, decodes=0, saves=0, restores=0, resets=0)

def common_core(vals, state, cu):
    return native_chunk(*vals, initial_state=state, output_final_state=True,
                        state_v_first=False, use_qk_l2norm_in_kernel=False, cu_seqlens=cu)

def gates(A_log, a, b, dt_bias):
    return -A_log.float().exp()*torch.nn.functional.softplus(a.float()+dt_bias.float()), b.sigmoid()

from img2blender.rl.sdk22.serving.components import ENABLED
compiled_gates = gates if "gatesseparate" in ENABLED else torch.compile(gates, dynamic=True)

def initialize_layer(layer, config):
    assert not config.cache_config.enable_prefix_caching, 'Prefix restore is a separate gate'
    assert config.speculative_config is None, 'MTP rollback is a separate gate'
    capacity = config.scheduler_config.max_num_seqs
    device = layer.A_log.device
    hk, hv = layer.num_k_heads//layer.tp_size, layer.num_v_heads//layer.tp_size
    example = torch.empty((1,hv,layer.head_k_dim,layer.head_v_dim),device=device,dtype=torch.float32)
    shapes = [(hk,layer.head_k_dim),(hk,layer.head_k_dim),(hv,layer.head_v_dim),(hv,),(hv,)]
    vals = [torch.empty((1,1,*shape),device=device,dtype=torch.float32 if i==3 else torch.bfloat16)
            for i,shape in enumerate(shapes)]
    layer._request_blocks = BlockState(capacity*2,example,vals,common_core)
    LAYERS[layer.prefix] = layer

original_load = GPUModelRunner.load_model
def load_model(self,*args,**kwargs):
    result = original_load(self,*args,**kwargs)
    layers = [m for m in self.model.modules() if isinstance(m,model.QwenGatedDeltaNetAttention)]
    assert len(layers)==48, len(layers)
    for layer in layers:initialize_layer(layer,self.vllm_config)
    return result
GPUModelRunner.load_model = load_model

original_update = GPUModelRunner._update_states
def update(self,scheduler_output):
    global RUNNER
    result = original_update(self,scheduler_output); RUNNER = self
    if not hasattr(self,'_request_block_slots'):
        def save(slot):
            COUNTERS['saves']+=1
            return {name:layer._request_blocks.save(slot) for name,layer in LAYERS.items()}
        def restore(slot,state):
            assert set(state)==set(LAYERS);COUNTERS['restores']+=1
            for name,layer in LAYERS.items():layer._request_blocks.restore(slot,state[name])
        def reset(slot):
            COUNTERS['resets']+=1
            for layer in LAYERS.values():layer._request_blocks.reset(slot)
        self._request_block_slots = RequestSlots(self.scheduler_config.max_num_seqs,save,restore,reset)
    positions = {rid:int(self.requests[rid].num_computed_tokens) for rid in scheduler_output.num_scheduled_tokens}
    self._request_block_assigned = self._request_block_slots.prepare(positions,
        finished=scheduler_output.finished_req_ids,version=VERSION)
    for rid,pos in positions.items():
        self._request_block_slots.commit(rid,pos,int(scheduler_output.num_scheduled_tokens[rid]),VERSION)
    return result
GPUModelRunner._update_states = update

original_build = GDNAttentionMetadataBuilder.build
def build(self,common_prefix_len,common_attn_metadata,*args,**kwargs):
    assert common_prefix_len==0
    meta = original_build(self,common_prefix_len,common_attn_metadata,*args,**kwargs)
    assert meta.spec_sequence_masks is None
    capacity = self.vllm_config.scheduler_config.max_num_seqs
    if not hasattr(self,'_request_slot_buffer'):
        self._request_slot_buffer = torch.arange(capacity,capacity*2,
            device=common_attn_metadata.query_start_loc.device,dtype=torch.long)
    size = meta.non_spec_state_indices_tensor.numel()
    assert size<=capacity
    slots = list(range(capacity,capacity+size))
    if RUNNER is not None and hasattr(RUNNER,'_request_block_assigned'):
        for i,rid in enumerate(RUNNER.input_batch.req_ids[:size]):
            if rid in RUNNER._request_block_assigned:slots[i]=RUNNER._request_block_assigned[rid]
    assert len(slots)==len(set(slots))
    self._request_slot_buffer[:size].copy_(torch.tensor(slots,device=self._request_slot_buffer.device))
    meta.request_slots = self._request_slot_buffer[:size]
    meta.request_slots_cpu = slots
    meta.request_starts_cpu = common_attn_metadata.query_start_loc_cpu.tolist()
    return meta
GDNAttentionMetadataBuilder.build = build

original_core = model.QwenGatedDeltaNetAttention._forward_core
def forward_core(self,*args,**kwargs):
    global ACTIVE
    previous=ACTIVE;ACTIVE=self
    try:return original_core(self,*args,**kwargs)
    finally:ACTIVE=previous
model.QwenGatedDeltaNetAttention._forward_core = forward_core

original_prep = model.fused_post_conv_prep
def prep(conv_output,a,b,A_log,dt_bias,num_k_heads,head_k_dim,head_v_dim,apply_l2norm,output_g_exp=False):
    if ACTIVE is None:
        return original_prep(conv_output,a,b,A_log,dt_bias,num_k_heads,head_k_dim,head_v_dim,apply_l2norm,output_g_exp)
    assert apply_l2norm and not output_g_exp
    q,k,v = ACTIVE.rearrange_mixed_qkv(conv_output)
    g,beta = compiled_gates(A_log,a,b,dt_bias)
    values=(l2norm(q).squeeze(0),l2norm(k).squeeze(0),v.squeeze(0),g,beta)
    if getattr(ACTIVE,'_full_capture',False):
        import img2blender.rl.sdk22.serving.layer_capture as layer_capture
        layer_capture.record_precore(values)
        layer_capture.record_raw_qk(q,k)
    return values
model.fused_post_conv_prep = prep

original_chunk = model.ChunkGatedDeltaRule.forward_native
def chunk(self,q,k,v,g,beta,**kwargs):
    if ACTIVE is None:return original_chunk(self,q,k,v,g,beta,**kwargs)
    assert kwargs.get('output_final_state') and not kwargs.get('use_qk_l2norm_in_kernel')
    meta = model.get_forward_context().attn_metadata[ACTIVE.prefix]
    start_index = meta.num_decodes if meta.num_prefills and meta.num_decodes else 0
    starts = meta.request_starts_cpu[start_index:start_index+meta.num_prefills+1]
    offset = starts[0];outputs=[];states=[]
    for i,(start,end) in enumerate(zip(starts,starts[1:])):
        if start==end:continue
        vals=[x[:,start-offset:end-offset].contiguous() for x in (q,k,v,g,beta)]
        y,state=ACTIVE._request_blocks.prefill(meta.request_slots_cpu[start_index+i],vals)
        outputs.append(y);states.append(state)
    COUNTERS['prefills']+=1
    return torch.cat(outputs,dim=1),torch.cat(states,dim=0).transpose(-1,-2).contiguous()
model.ChunkGatedDeltaRule.forward_native = chunk

def decode(q,k,v,a,b,A_log,dt_bias):
    assert ACTIVE is not None
    meta=model.get_forward_context().attn_metadata[ACTIVE.prefix]
    assert meta.spec_sequence_masks is None
    g,beta=compiled_gates(A_log,a,b,dt_bias)
    vals=[l2norm(q),l2norm(k),v,g.unsqueeze(0),beta.unsqueeze(0)]
    if getattr(ACTIVE,'_full_capture',False):
        import img2blender.rl.sdk22.serving.layer_capture as layer_capture
        layer_capture.record_precore(vals)
        layer_capture.record_raw_qk(q,k)
    assert q.shape[1]<=meta.request_slots.numel()
    result=ACTIVE._request_blocks.decode(meta.request_slots[:q.shape[1]],vals)
    COUNTERS['decodes']+=1
    return result

def packed_decode(mixed_qkv,a,b,A_log,dt_bias,scale,initial_state,out,ssm_state_indices,use_qk_l2norm_in_kernel=True,**kwargs):
    assert ACTIVE is not None and use_qk_l2norm_in_kernel
    assert scale==ACTIVE.head_k_dim**-0.5 and not kwargs
    q,k,v=ACTIVE.rearrange_mixed_qkv(mixed_qkv)
    y,state=decode(q,k,v,a,b,A_log,dt_bias)
    out.copy_(y.squeeze(0).unsqueeze(1))
    # Authoritative recurrence state is request-owned; native cache is diagnostic.
    return None
model.fused_recurrent_gated_delta_rule_packed_decode = packed_decode

def sigmoid_update(A_log,a,b,dt_bias,q,k,v,initial_state,inplace_final_state,cu_seqlens,ssm_state_indices,use_qk_l2norm_in_kernel=True,**kwargs):
    assert not kwargs and inplace_final_state and use_qk_l2norm_in_kernel
    y,state=decode(q,k,v,a,b,A_log,dt_bias)
    return y,state.transpose(-1,-2).contiguous()
model.fused_sigmoid_gating_delta_rule_update = sigmoid_update

def audit():
    assert len(LAYERS)==48
    assert all(layer.chunk_gated_delta_rule.gdn_prefill_backend=='triton' for layer in LAYERS.values())
    return dict(layers=len(LAYERS),counters=COUNTERS.copy(),block=128,
                prefix=False,mtp=False,version=VERSION,production_qualified=False)
