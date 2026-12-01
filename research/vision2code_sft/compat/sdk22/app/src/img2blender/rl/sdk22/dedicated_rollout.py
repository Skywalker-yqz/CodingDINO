"""One physical GPU per inner TP worker for dedicated non-colocated rollout."""
import os
def configure(worker):
    if worker.cfg['colocated']['enabled'] or worker.fraction_of_gpus!=1:
        raise ValueError('This qualified runtime requires dedicated full-GPU rollout bundles')
    os.environ['VLLM_RAY_PER_WORKER_GPUS']='1'
    return {'inner_worker_gpu_request':1,'reason':'Ray2.31 fractional bundle packing otherwise duplicates physical GPUs'}
