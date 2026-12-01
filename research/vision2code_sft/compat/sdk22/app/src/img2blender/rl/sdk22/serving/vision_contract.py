"""Native-compatible visual arithmetic, installed before model compilation."""
from types import MethodType
import torch
from img2blender.rl.sdk22.serving.canonical_vision_position import canonical_interpolate
from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer, Qwen3_VisionPatchEmbed
from vllm.model_executor.layers.linear import UnquantizedLinearMethod, QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.batch_invariant import matmul_persistent
from img2blender.rl.sdk22.serving.components import ordered_sum

@torch.library.custom_op('sdk22_align::patch_conv',mutates_args=())
def patch_conv(x:torch.Tensor,w:torch.Tensor,b:torch.Tensor)->torch.Tensor:
    shaped=x.reshape(-1,*w.shape[1:]).to(dtype=w.dtype)
    return torch.nn.functional.conv3d(shaped,w,b,stride=tuple(w.shape[2:])).reshape(-1,w.shape[0])
@patch_conv.register_fake
def fake_patch(x,w,b):return torch.empty((x.shape[0],w.shape[0]),device=x.device,dtype=w.dtype)
def patch_forward(self,x):return patch_conv(x,self.proj.weight,self.proj.bias)
Qwen3_VisionPatchEmbed.forward=patch_forward
Qwen3_VisionTransformer.fast_pos_embed_interpolate=canonical_interpolate

@torch.library.custom_op('sdk22_align::vision_norm',mutates_args=())
def layernorm(x:torch.Tensor,w:torch.Tensor,b:torch.Tensor,eps:float)->torch.Tensor:
    from transformer_engine.pytorch.module._common import apply_normalization
    return apply_normalization(x.reshape(-1,x.shape[-1]).contiguous(),None,w.contiguous(),b.contiguous(),
        eps,None,x.dtype,'LayerNorm',0,False)[0].reshape(x.shape)
@layernorm.register_fake
def fake_norm(x,w,b,eps):return torch.empty_like(x)
def norm_forward(self,x):return layernorm(x,self.weight,self.bias,self.eps)

@torch.library.custom_op('sdk22_align::fused_bias',mutates_args=())
def fused_bias(x:torch.Tensor,w:torch.Tensor,b:torch.Tensor)->torch.Tensor:
    return matmul_persistent(x.reshape(-1,x.shape[-1]),w.t(),bias=b).reshape(*x.shape[:-1],w.shape[0])
@fused_bias.register_fake
def fake_bias(x,w,b):return torch.empty((*x.shape[:-1],w.shape[0]),device=x.device,dtype=x.dtype)

@torch.library.custom_op('sdk22_align::vision_fc1_separate_bias',mutates_args=())
def separate_fc1_bias(x:torch.Tensor,w:torch.Tensor,b:torch.Tensor)->torch.Tensor:
    assert x.dtype==w.dtype==b.dtype==torch.bfloat16
    # Match learner: materialize BF16 GEMM before the separate bias addition.
    y=matmul_persistent(x.reshape(-1,x.shape[-1]),w.t()).reshape(*x.shape[:-1],w.shape[0])
    return y+b
@separate_fc1_bias.register_fake
def fake_separate_fc1(x,w,b):return torch.empty((*x.shape[:-1],w.shape[0]),device=x.device,dtype=x.dtype)

original_apply=UnquantizedLinearMethod.apply
def apply(self,layer,x,bias=None):
    if getattr(layer,"_native_fc1_bias_boundary",False):
        assert bias is not None
        return separate_fc1_bias(x,layer.weight,bias)
    if (isinstance(layer,QKVParallelLinear) or getattr(layer,'_sdk22_merger_bias',False)) and bias is not None:
        assert x.dtype==layer.weight.dtype==bias.dtype==torch.bfloat16
        return fused_bias(x,layer.weight,bias)
    return original_apply(self,layer,x,bias)
UnquantizedLinearMethod.apply=apply

def visual_row(self,x):
    assert self.input_is_parallel and self.reduce_results
    out=ordered_sum(self.quant_method.apply(self,x,None))
    if self.bias is not None and not self.skip_bias_add:out=out+self.bias
    return (out,self.bias if self.skip_bias_add else None) if self.return_bias else out

original_init=Qwen3_VisionTransformer.__init__
def init(self,*args,**kwargs):
    original_init(self,*args,**kwargs)
    for m in self.modules():
        if isinstance(m,torch.nn.LayerNorm):m.forward=MethodType(norm_forward,m)
        if isinstance(m,RowParallelLinear):m.forward=MethodType(visual_row,m)
    self.merger.linear_fc1._sdk22_merger_bias=True
    for block in self.blocks:block.mlp.linear_fc1._native_fc1_bias_boundary=True
Qwen3_VisionTransformer.__init__=init

def audit(model):
    visual=model.visual
    norms=[m for m in visual.modules() if isinstance(m,torch.nn.LayerNorm)]
    assert norms and all(m.forward.__func__ is norm_forward for m in norms)
    assert visual.merger.linear_fc1._sdk22_merger_bias
    assert all(block.mlp.linear_fc1._native_fc1_bias_boundary for block in visual.blocks)
    return dict(norms=len(norms),position='four-tap materialized BF16',weight_cache=False)
