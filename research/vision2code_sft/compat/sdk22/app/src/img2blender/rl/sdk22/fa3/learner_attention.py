"""Opt-in FA3 for both language CP attention and packed visual attention."""
from types import MethodType
import torch
from img2blender.rl.sdk22.fa3.common import learner_varlen


def vision_forward(self, query, key, value, attention_mask, attn_mask_type,
                   attention_bias=None, packed_seq_params=None, **kwargs):
    p=packed_seq_params
    assert p is not None and p.qkv_format=='thd'
    assert attention_bias is None and attention_mask is None and not kwargs, kwargs
    assert 'causal' not in str(attn_mask_type)
    assert self.config.attention_dropout==0 and self.config.context_parallel_size==1
    assert query.ndim==key.ndim==value.ndim==3
    assert query.dtype==key.dtype==value.dtype==torch.bfloat16
    cq=p.cu_seqlens_q_padded if p.cu_seqlens_q_padded is not None else p.cu_seqlens_q
    ck=p.cu_seqlens_kv_padded if p.cu_seqlens_kv_padded is not None else p.cu_seqlens_kv
    result=learner_varlen(query,key,value,cq,ck,p.max_seqlen_q,p.max_seqlen_kv,
                          causal=False,softmax_scale=self._unified_fa3_scale)
    return result.reshape(len(query),-1)


def install(model):
    from img2blender.rl.sdk22.fa3.library_audit import audit
    library = audit()
    import img2blender.rl.sdk22.shared.native_cp_fullkv as language
    language.flash_attn_varlen_func=learner_varlen
    records=[]
    for name,module in model.named_modules():
        if not name.endswith('self_attention.core_attention'):continue
        if 'language_model' in name:
            assert module.forward.__func__ is language.forward
            records.append(dict(name=name,kind='language',fa=3))
        elif 'vision' in name:
            scale=[getattr(module,k).softmax_scale for k in ('flash_attention','fused_attention','unfused_attention')]
            assert all(float(x)==float(scale[0]) for x in scale)
            module._unified_fa3_scale=float(scale[0])
            module.forward=MethodType(vision_forward,module)
            records.append(dict(name=name,kind='vision',fa=3))
    assert records,'No FA3 attention modules installed'
    return dict(library=library, modules=records,backward='native FlashAttnVarlenFunc autograd',production_qualified=False)
