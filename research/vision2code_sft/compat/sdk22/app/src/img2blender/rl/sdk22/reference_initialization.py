"""Make frozen-reference construction neutral to the policy's RNG state.

Policy checkpoint loading precedes reference construction in NeMo. Preserve the
state around that call so constructing the frozen model cannot advance the
restored training streams. The reference function itself runs unchanged.
"""
import inspect
from contextlib import contextmanager


def find_reference_call(parent):
    queue=[parent];seen=set()
    while queue:
        fn=queue.pop()
        if id(fn) in seen:continue
        seen.add(id(fn))
        if inspect.ismethod(fn):queue.append(fn.__func__);continue
        if not inspect.isfunction(fn):continue
        if 'setup_reference_model_state' in fn.__code__.co_names:
            if 'setup_reference_model_state' not in fn.__globals__:
                raise RuntimeError('Reference call no longer resolves through constructor globals')
            return fn
        if hasattr(fn,'__wrapped__'):queue.append(fn.__wrapped__)
        for cell in fn.__closure__ or ():
            try:value=cell.cell_contents
            except ValueError:continue
            if inspect.isfunction(value) or inspect.ismethod(value):queue.append(value)
    raise RuntimeError('Could not locate the actual reference setup call')


def capture_rng():
    import random; import numpy as np; import torch
    from megatron.core import tensor_parallel
    def clone(state):
        if torch.is_tensor(state):return state.clone()
        if isinstance(state,torch.Generator) and hasattr(state,'clone_state'):return state.clone_state()
        raise TypeError('Unsupported model-parallel RNG state: '+str(type(state)))
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state().clone(),
                device=torch.cuda.current_device(),cuda=torch.cuda.get_rng_state().clone(),
                tracker={k:clone(v) for k,v in tensor_parallel.get_cuda_rng_tracker().get_states().items()})


def restore_rng(state):
    import random; import numpy as np; import torch
    from megatron.core import tensor_parallel
    if torch.cuda.current_device()!=state['device']:
        raise RuntimeError('Reference construction changed the policy CUDA device')
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'],device=state['device'])
    tensor_parallel.get_cuda_rng_tracker().set_states(state['tracker'])


def digest_rng(state):
    from img2blender.rl.sdk22.shared.checkpoint_full_audit import full_value_digest
    from megatron.core.tensor_parallel.random import convert_cuda_rng_state
    numpy=state['numpy']
    return full_value_digest(dict(state,numpy=(numpy[0],numpy[1].tolist(),*numpy[2:]),
        tracker={k:convert_cuda_rng_state(v,to_graphable=False) for k,v in state['tracker'].items()}))


@contextmanager
def preserve_reference_rng(parent):
    constructor=find_reference_call(parent);table=constructor.__globals__
    original=table['setup_reference_model_state']
    report=dict(calls=0,preserved=True,constructor=constructor.__qualname__)
    def protected(*args,**kwargs):
        state=capture_rng();before=digest_rng(state)
        try:return original(*args,**kwargs)
        finally:
            restore_rng(state)
            same=before==digest_rng(capture_rng())
            report['calls']+=1;report['preserved']=report['preserved'] and same
            if not same:raise RuntimeError('Frozen-reference initialization failed to restore the policy RNG')
    table['setup_reference_model_state']=protected
    try:yield report
    finally:table['setup_reference_model_state']=original
