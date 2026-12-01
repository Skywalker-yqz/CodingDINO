"""Opt-in canonical language row forward; leave column and row backward unchanged."""
from contextvars import ContextVar
import functools
from img2blender.rl.sdk22.shared.ordered_row_collectives import ordered_reduce_scatter, ordered_sum
_active=ContextVar('language_row_canonical_forward',default=False)

def install(model):
    from transformer_engine.pytorch.module import linear
    from megatron.core.extensions.transformer_engine import TERowParallelLinear
    for key,operation in [('allreduce',ordered_sum),('reduce_scatter_along_first_dim',ordered_reduce_scatter)]:
        original=getattr(linear,key)
        if getattr(original,'_language_canonical',False):continue
        @functools.wraps(original)
        def reduce(tensor,tp_group,*args,_original=original,_operation=operation,**kwargs):
            if _active.get():
                assert not args and not kwargs.get('async_op',False),'Unexpected asynchronous row forward'
                return _operation(tensor,tp_group,block_rows=1024),None
            return _original(tensor,tp_group,*args,**kwargs)
        reduce._language_canonical=True
        setattr(linear,key,reduce)
    names=[]
    for name,module in model.named_modules():
        if 'language_model' not in name or not isinstance(module,TERowParallelLinear):continue
        assert getattr(module,'symmetric_ar_type',None) is None,name
        if not getattr(module,'_language_canonical_installed',False):
            original=module.forward
            @functools.wraps(original)
            def forward(*args,_original=original,**kwargs):
                token=_active.set(True)
                try:return _original(*args,**kwargs)
                finally:_active.reset(token)
            module.forward=forward;module._language_canonical_installed=True
        names.append({'name':name,'sequence_parallel':bool(module.sequence_parallel)})
    assert names
    return {'modules':names,'sum_order':'ascending TP group rank','block_rows':1024,'backward':'original TE collectives'}
