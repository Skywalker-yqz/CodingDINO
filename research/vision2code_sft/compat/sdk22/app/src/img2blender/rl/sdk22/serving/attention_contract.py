"""General attention scheduling candidates; no tolerance or dtype changes."""
from img2blender.rl.sdk22.serving.components import ENABLED, CASE
if 'vfa2' in ENABLED:
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer
    original_init=Qwen3_VisionTransformer.__init__
    def visual_init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        for block in self.blocks:
            assert block.attn.attn.is_flash_attn_backend
            block.attn.attn._fa_version=2
    Qwen3_VisionTransformer.__init__=visual_init
if 'fasingle' in ENABLED:
    import vllm.v1.attention.backends.flash_attn as attention
    original_schedule=attention.get_scheduler_metadata
    original_attention=attention.flash_attn_varlen_func
    def schedule(*args,**kwargs):
        assert not args, 'New SDK signature: verify before executing'
        kwargs=dict(kwargs);kwargs['num_splits']=CASE.attention_splits
        return original_schedule(**kwargs)
    def forward(*args,**kwargs):
        assert not args, 'New SDK signature: verify before executing'
        kwargs=dict(kwargs)
        if kwargs.get('fa_version')==3:kwargs['num_splits']=CASE.attention_splits
        if 'padq' in ENABLED and kwargs.get('fa_version')==3:
            from img2blender.rl.sdk22.serving.query_padding import padded_call
            return padded_call(original_attention,**kwargs)
        return original_attention(**kwargs)
    forward.__wrapped__=original_attention
    schedule.__wrapped__=original_schedule
    attention.get_scheduler_metadata=schedule
    attention.flash_attn_varlen_func=forward
