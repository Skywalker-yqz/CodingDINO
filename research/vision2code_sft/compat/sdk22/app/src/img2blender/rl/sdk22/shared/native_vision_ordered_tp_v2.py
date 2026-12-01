"""Opt-in TE visual row forward-only sum; retain TE backward collectives."""
from contextvars import ContextVar
import functools
from img2blender.rl.sdk22.shared.ordered_tp_reduce_v2 import ordered_sum
_active=ContextVar('visual_ordered_row_forward',default=False)

def install(model):
    from transformer_engine.pytorch.module import linear
    from megatron.core.extensions.transformer_engine import TERowParallelLinear
    if not getattr(linear.allreduce,'_visual_ordered',False):
        original=linear.allreduce
        @functools.wraps(original)
        def allreduce(tensor,tp_group,*args,_original=original,**kwargs):
            if _active.get():
                assert not args and not kwargs.get('async_op',False),'Unexpected async forward reduce'
                return ordered_sum(tensor,tp_group),None
            return _original(tensor,tp_group,*args,**kwargs)
        allreduce._visual_ordered=True
        linear.allreduce=allreduce
    names=[]
    for name,module in model.named_modules():
        if 'vision' not in name or 'language_model' in name or not isinstance(module,TERowParallelLinear):continue
        assert not module.sequence_parallel,name
        assert getattr(module,'symmetric_ar_type',None) is None,name
        if not getattr(module,'_ordered_visual_installed',False):
            original=module.forward
            @functools.wraps(original)
            def forward(*args,_original=original,**kwargs):
                token=_active.set(True)
                try:return _original(*args,**kwargs)
                finally:_active.reset(token)
            module.forward=forward;module._ordered_visual_installed=True
        names.append(name)
    assert names,'No TE visual row layers found'
    return {'modules':names,'scope':'visual row forward only','dtype':'BF16','order':'ascending group rank','block_rows':256}
