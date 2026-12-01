"""Complete remaining arithmetic contracts without old runtime imports.

Preserves BF16 model/state interfaces, Graph, original inputs and thresholds.
These are validation candidates, not an enabled production patch.
"""
import os
_FA_VERSION=3 if os.environ.get("IMG2BLENDER_ATTENTION_PROFILE")=="fa3" else 2
from types import MethodType
import torch
from img2blender.rl.sdk22.serving.components import ENABLED
import img2blender.rl.sdk22.serving.fixed_inductor_reductions as fixed_inductor_reductions
import img2blender.rl.sdk22.serving.fixed_fla_l2 as fixed_fla_l2
fixed_inductor_reductions.install()
fixed_fla_l2.install()

if 'gnorm' in ENABLED:
    from vllm.model_executor.layers.layernorm import RMSNormGated
    # The old accepted BI path used this compiled expression, not the newly
    # selected fused CUDA norm. Fixed Inductor launches keep its reduction order.
    RMSNormGated.forward_cuda=RMSNormGated.forward_native

if 'conv' in ENABLED:
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    import img2blender.rl.sdk22.serving.diagnostic_conv_fp32 as conv
    gdn.causal_conv1d_fn=conv.causal_conv1d_fn
    gdn.causal_conv1d_update=conv.causal_conv1d_update

if 'vrotary' in ENABLED:
    from img2blender.rl.sdk22.serving.canonical_vision_rotary import frequencies, rotate
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer
    def rotary_positions(self,grids):
        if torch.is_tensor(grids):grids=grids.tolist()
        return frequencies(grids,self.hidden_size//self.num_heads,self.spatial_merge_size,self.pos_embed.weight.device)
    def rotary_forward(self,x,cos,sin):
        assert self.is_neox_style
        return rotate(x,cos,sin)
    original_init=Qwen3_VisionTransformer.__init__
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        for block in self.blocks:
            block.attn.apply_rotary_emb.forward=MethodType(rotary_forward,block.attn.apply_rotary_emb)
            assert block.attn.attn.is_flash_attn_backend
            block.attn.attn._fa_version=_FA_VERSION
    Qwen3_VisionTransformer.__init__=init
    Qwen3_VisionTransformer.rot_pos_emb=rotary_positions

if 'attnbound' in ENABLED:
    import vllm.v1.attention.backends.flash_attn as attention
    original_attention=attention.flash_attn_varlen_func
    def attention_bound(*args,**kwargs):
        if not args and kwargs.get('fa_version')==2 and kwargs.get('block_table') is not None:
            kwargs=dict(kwargs);kwargs['max_seqlen_q']=max(kwargs['max_seqlen_q'],128)
        return original_attention(*args,**kwargs)
    attention.flash_attn_varlen_func=attention_bound

def audit(model):
    counts={}
    if 'gnorm' in ENABLED:
        assert RMSNormGated.forward_cuda is RMSNormGated.forward_native
        counts['gated_norm']=sum(isinstance(m,RMSNormGated) for m in model.modules())
    if 'conv' in ENABLED:
        assert gdn.causal_conv1d_fn is conv.causal_conv1d_fn
        assert gdn.causal_conv1d_update is conv.causal_conv1d_update
    if 'vrotary' in ENABLED:
        assert Qwen3_VisionTransformer.rot_pos_emb is rotary_positions
        counts['visual_fa'+str(_FA_VERSION)]=len(model.visual.blocks)
    if 'attnbound' in ENABLED:
        from img2blender.rl.sdk22.serving.wrapper_audit import contains_wrapper
        assert contains_wrapper(attention.flash_attn_varlen_func, attention_bound), "attention bound missing from active wrapper chain"
    return dict(counts=counts,fixed_reductions=fixed_inductor_reductions.RECORDS,
                vision_fa=_FA_VERSION if 'vrotary' in ENABLED else 'native',production_qualified=False)
