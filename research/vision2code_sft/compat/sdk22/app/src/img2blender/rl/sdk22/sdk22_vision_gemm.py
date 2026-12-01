"""Use rollout's batch-invariant BF16 vision GEMM in TE forward only.

Keep TE's saved tensors, backward kernels and distributed gradient reductions.
No tensor-value caching or sample-specific shape branches are used.
"""
from contextvars import ContextVar
import functools
import inspect
_active=ContextVar('canonical_vision_gemm',default=False)

def install(model):
    import torch
    from transformer_engine.pytorch import Linear,LayerNormLinear
    from transformer_engine.pytorch.module import linear,layernorm_linear
    from vllm.model_executor.layers.batch_invariant import matmul_persistent
    for owner in (linear,layernorm_linear):
        original=owner.general_gemm
        if getattr(original,'_canonical_vision_forward',False):continue
        @functools.wraps(original)
        def gemm(weight,inp,*args,_original=original,**kwargs):
            if not _active.get() or kwargs.get('grad',False):
                return _original(weight,inp,*args,**kwargs)
            bound=inspect.signature(_original).bind(weight,inp,*args,**kwargs)
            bound.apply_defaults()
            kwargs=dict(bound.arguments)
            assert kwargs.get('layout','TN')=='TN'
            assert weight.dtype==inp.dtype==torch.bfloat16
            assert kwargs.get('out_dtype',inp.dtype)==torch.bfloat16
            for key in ('quantization_params','out','ub','ub_type','extra_output'):
                assert kwargs.get(key) is None,(key,kwargs.get(key))
            assert not kwargs.get('gelu',False) and not kwargs.get('accumulate',False)
            bias=kwargs.get('bias')
            if bias is not None:assert bias.dtype==torch.bfloat16
            y=matmul_persistent(inp.reshape(-1,inp.shape[-1]),weight.t(),bias=bias)
            y=y.reshape(*inp.shape[:-1],weight.shape[0])
            return y,None,None,None
        gemm._canonical_vision_forward=True
        owner.general_gemm=gemm
    names=[]
    for name,module in model.named_modules():
        if 'vision' not in name or 'language_model' in name or not isinstance(module,(Linear,LayerNormLinear)):continue
        if not getattr(module,'_canonical_vision_gemm',False):
            original=module.forward
            @functools.wraps(original)
            def forward(*args,_original=original,**kwargs):
                token=_active.set(True)
                try:return _original(*args,**kwargs)
                finally:_active.reset(token)
            module.forward=forward;module._canonical_vision_gemm=True
        names.append(name)
    assert names,'No visual TE linear modules found'
    return {'modules':names,'forward':'vLLM matmul_persistent, BF16 inputs/output, fused bias','backward':'unchanged TE autograd and collectives','scope':'all visual Linear and LayerNormLinear, no per-sample branches'}
