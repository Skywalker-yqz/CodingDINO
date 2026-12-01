"""Isolated SDK 2.2 numerical contracts, installed before load/compile/Graph.

Inference diagnostics only; no weight or output cache, no global BI flag, and
no imports of the old worker inheritance chain. Every component is opt-in.
"""
import inspect
import os
import torch
from img2blender.rl.sdk22.serving.contracts import cases

CASE = next(c for c in cases() if c.name == os.environ['SCREEN_CASE'])
ENABLED = set(CASE.components.split('+'))
NORM_LAYOUTS = set()

if 'gemm' in ENABLED:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.batch_invariant import linear_batch_invariant

    @torch.library.custom_op('sdk22_align::fixed_linear', mutates_args=())
    def fixed_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        assert x.dtype == w.dtype == torch.bfloat16
        result=linear_batch_invariant(x,w)
        if 'trace' in ENABLED:
            import img2blender.rl.sdk22.serving.layer_capture as layer_capture
            layer_capture.record_linear_boundary(x,w,result)
        return result

    @fixed_linear.register_fake
    def fixed_linear_fake(x, w):
        return torch.empty((*x.shape[:-1], w.shape[0]), device=x.device, dtype=x.dtype)

    original_apply = UnquantizedLinearMethod.apply

    def fixed_apply(self, layer, x, bias=None):
        if bias is None and x.dtype == layer.weight.dtype == torch.bfloat16:
            return fixed_linear(x, layer.weight)
        return original_apply(self, layer, x, bias)

    UnquantizedLinearMethod.apply = fixed_apply

if 'norm' in ENABLED:
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    @torch.library.custom_op('sdk22_align::te_norm', mutates_args=())
    def te_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        from transformer_engine.pytorch.module._common import apply_normalization
        assert x.dtype == w.dtype == torch.bfloat16
        if len(NORM_LAYOUTS)<64:NORM_LAYOUTS.add((tuple(x.shape),tuple(x.stride()),x.is_contiguous()))
        result=apply_normalization(x.reshape(-1, x.shape[-1]).contiguous(), None, w.contiguous(), None,
            eps, None, x.dtype, 'RMSNorm', 0, True)[0].reshape(x.shape)
        if 'trace' in ENABLED:
            import img2blender.rl.sdk22.serving.layer_capture as layer_capture
            layer_capture.record_norm_boundary(x,w,result)
        return result

    @te_norm.register_fake
    def te_norm_fake(x, w, eps):
        return torch.empty_like(x)

    def norm_forward(self, x, residual=None):
        if residual is None:
            return te_norm(x, self.weight, self.variance_epsilon)
        combined = x + residual
        return te_norm(combined, self.weight, self.variance_epsilon), combined

    GemmaRMSNorm.forward_native = norm_forward

if 'ordered' in ENABLED:
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.distributed import get_tp_group
    import torch.distributed as dist

    @torch.library.custom_op('sdk22_align::ordered_sum', mutates_args=())
    def ordered_sum(x: torch.Tensor) -> torch.Tensor:
        group = get_tp_group().device_group
        world = dist.get_world_size(group)
        flat = x.reshape(-1, x.shape[-1])
        out = torch.empty_like(flat)
        for start in range(0, len(flat), 1024):
            part = flat[start:start+1024].contiguous()
            gathered = torch.empty((world*len(part), part.shape[-1]), device=x.device, dtype=x.dtype)
            dist.all_gather_into_tensor(gathered, part, group=group)
            parts = gathered.view(world, *part.shape)
            total = parts[0].clone()
            for rank in range(1, world):
                total = total + parts[rank]
            out[start:start+len(part)].copy_(total)
        return out.reshape(x.shape)

    @ordered_sum.register_fake
    def ordered_fake(x):
        return torch.empty_like(x)

    original_init = RowParallelLinear.__init__
    signature = inspect.signature(original_init)
    original_forward = RowParallelLinear.forward

    def row_init(self, *args, **kwargs):
        prefix = signature.bind(self, *args, **kwargs).arguments.get('prefix', '')
        original_init(self, *args, **kwargs)
        self._sdk22_ordered = 'visual' not in prefix

    def row_forward(self, x):
        if not self._sdk22_ordered:
            return original_forward(self, x)
        assert self.input_is_parallel and self.reduce_results
        out = ordered_sum(self.quant_method.apply(self, x, None))
        if not self.skip_bias_add and self.bias is not None:
            out = out + self.bias
        bias = self.bias if self.skip_bias_add else None
        return (out, bias) if self.return_bias else out

    RowParallelLinear.__init__ = row_init
    RowParallelLinear.forward = row_forward

def audit(model):
    counts = {}
    if 'gemm' in ENABLED:
        assert UnquantizedLinearMethod.apply is fixed_apply or 'vision' in ENABLED
        counts['gemm'] = sum(isinstance(getattr(m, 'quant_method', None), UnquantizedLinearMethod)
                             and getattr(m, 'bias', None) is None for m in model.modules())
    if 'norm' in ENABLED:
        assert GemmaRMSNorm.forward_native is norm_forward
        counts['norm'] = sum(isinstance(m, GemmaRMSNorm) for m in model.modules())
    if 'ordered' in ENABLED:
        assert RowParallelLinear.forward is row_forward
        counts['ordered'] = sum(getattr(m, '_sdk22_ordered', False) for m in model.modules())
    assert all(n > 0 for n in counts.values()), counts
    import vllm.envs as envs
    if 'plaoff' in ENABLED:
        assert not envs.VLLM_PPU_USE_PLA
    gdn = [dict(name=n, backend=str(getattr(getattr(m, 'chunk_gated_delta_rule', None), 'gdn_prefill_backend', None)),
                packed_decode=getattr(m, 'enable_packed_recurrent_decode', None))
           for n, m in model.named_modules() if type(m).__name__ == 'QwenGatedDeltaNetAttention']
    assert len(gdn) == 48, len(gdn)
    extra={}
    if 'gdn' in ENABLED:extra['request_state']=gdn_contract.audit();extra['complete']=complete_contract.audit(model)
    if 'vision' in ENABLED:extra['vision']=vision_contract.audit(model)
    if 'rope' in ENABLED:extra['rope']='opaque BF16 products'
    if 'vfa2' in ENABLED:
        assert all(b.attn.attn._fa_version==2 for b in model.visual.blocks)
        extra['visual_fa_only']=2
    if 'fasingle' in ENABLED:
        import vllm.v1.attention.backends.flash_attn as attention
        assert attention.flash_attn_varlen_func is attention_contract.forward
        assert attention.get_scheduler_metadata is attention_contract.schedule
        extra['fa3_splits']=1
    return dict(extra=extra,components=sorted(ENABLED), counts=counts,norm_layouts=sorted(NORM_LAYOUTS), pla=envs.VLLM_PPU_USE_PLA,
                gdn=gdn, scope='inference component isolation; not training qualification')

if 'rope' in ENABLED:
    import img2blender.rl.sdk22.serving.language_rope_opaque as language_rope_opaque
if 'vision' in ENABLED:
    import img2blender.rl.sdk22.serving.vision_contract as vision_contract
if 'gdn' in ENABLED:
    import img2blender.rl.sdk22.serving.gdn_contract as gdn_contract
import img2blender.rl.sdk22.serving.complete_contract as complete_contract

# Applied inside existing opaque attention, never via an outer compiled-layer hook.
if 'vfa2' in ENABLED or 'fasingle' in ENABLED:
    import img2blender.rl.sdk22.serving.attention_contract as attention_contract

# Isolated final projection/normalization candidates; unchanged BF16 head output.
if 'headfixed' in ENABLED:
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    original_embedding_apply = UnquantizedEmbeddingMethod.apply
    def fixed_embedding_apply(self, layer, x, bias=None):
        if bias is None and x.dtype == layer.weight.dtype == torch.bfloat16:
            return fixed_linear(x, layer.weight)
        return original_embedding_apply(self, layer, x, bias)
    UnquantizedEmbeddingMethod.apply = fixed_embedding_apply
if 'softmaxrow' in ENABLED:
    from vllm.v1.sample.sampler import Sampler
    def row_logprobs(logits):
        return torch.cat([row.log_softmax(dim=-1,dtype=torch.float32) for row in logits.split(1,dim=0)],dim=0)
    Sampler.compute_logprobs = staticmethod(row_logprobs)

from img2blender.rl.sdk22.canonical_gated_norm import install_rollout
install_rollout()
