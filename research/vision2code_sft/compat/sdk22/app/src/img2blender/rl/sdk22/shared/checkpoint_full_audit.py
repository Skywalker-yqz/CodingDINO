"""Opt-in complete value hashing for checkpoint qualification, bounded copies.
Not a substitute for an actual save/restart/update test.
"""
import hashlib; import json

def tensor_chunks(tensor, max_bytes=8*1024*1024):
    import torch
    if max_bytes < tensor.element_size():raise ValueError('Chunk cannot hold one element')
    tensor=tensor.detach()
    if not tensor.numel():return
    if not tensor.is_contiguous():
        for row in tensor.unbind(0):
            yield from tensor_chunks(row,max_bytes)
        return
    flat=tensor.reshape(-1);count=max(1,max_bytes//tensor.element_size())
    for start in range(0,flat.numel(),count):
        yield flat[start:start+count].cpu().contiguous().view(torch.uint8).numpy().tobytes()

def full_value_digest(value,max_bytes=8*1024*1024):
    import torch
    digest=hashlib.sha256()
    def header(kind,content):
        raw=json.dumps([kind,content],ensure_ascii=False,separators=(',',':')).encode()
        digest.update(len(raw).to_bytes(8,'big'));digest.update(raw)
    def visit(item):
        if torch.is_tensor(item):
            header('tensor',[str(item.dtype),list(item.shape)])
            for chunk in tensor_chunks(item,max_bytes):digest.update(chunk)
        elif isinstance(item,dict):
            header('dict',len(item))
            for key in sorted(item,key=lambda x:(type(x).__name__,str(x))):visit(key);visit(item[key])
        elif isinstance(item,(list,tuple)):
            header(type(item).__name__,len(item))
            for child in item:visit(child)
        elif item is None or isinstance(item,(str,int,float,bool)):
            header(type(item).__name__,item)
        elif isinstance(item,(torch.dtype,torch.device)):
            header(type(item).__name__,str(item))
        else:raise TypeError('Unverified checkpoint value type: '+str(type(item)))
    visit(value);return digest.hexdigest()

def native_rng_digest():
    import random
    import numpy as np
    import torch
    from megatron.core import tensor_parallel
    from megatron.core.tensor_parallel.random import convert_cuda_rng_state
    numpy_state = np.random.get_state()
    state = {
        'python': random.getstate(),
        'numpy': (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(),
        'tracker': {k: convert_cuda_rng_state(v, to_graphable=False)
                    for k, v in tensor_parallel.get_cuda_rng_tracker().get_states().items()},
    }
    return full_value_digest(state)

def master_parameter_payload(optimizer):
    children = getattr(optimizer, 'chained_optimizers', None)
    if children is not None:
        return [master_parameter_payload(child) for child in children]
    names = ('fp32_from_float16_groups', 'shard_fp32_from_float16_groups')
    return {name: getattr(optimizer, name) for name in names if hasattr(optimizer, name)}

def full_worker_receipt(worker):
    import torch
    from megatron.core.optimizer import ChainedOptimizer
    optimizer=worker.optimizer
    states=optimizer.state if isinstance(optimizer,ChainedOptimizer) else optimizer._get_state()
    # Preserve optimizer slot order, but never hash parameter object addresses.
    payload=[(i,state) for i,(_,state) in enumerate(states.items())]
    return {'rank':torch.distributed.get_rank(),
        'weights':{'sha256':full_value_digest(list(worker.model.named_parameters())),
                   'coverage':'every logical tensor byte, bounded CPU copies'},
        'optimizer':{'sha256':full_value_digest(payload),'state_slots':len(payload),
                     'coverage':'all per-slot state values including tensor bytes'},
        'master_parameters_sha256':full_value_digest(master_parameter_payload(optimizer)),
        'native_rng_sha256':native_rng_digest(),
        'scheduler_sha256':full_value_digest(worker.scheduler.state_dict()),
        'scheduler_num_steps':getattr(worker.scheduler,'num_steps',None),
        'native_load_rng':worker.mcore_state.cfg.checkpoint.load_rng}
