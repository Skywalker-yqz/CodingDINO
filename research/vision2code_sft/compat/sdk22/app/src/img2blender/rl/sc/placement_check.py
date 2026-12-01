"""Real Ray/MCore placement and broadcast check, without loading model weights."""
import os
import socket
import time
from datetime import timedelta

import ray
import torch
import torch.distributed as dist


class PlacementCheckImpl:
    @staticmethod
    def configure_worker(*args, **kwargs):
        from nemo_rl.models.policy.workers.megatron_policy_worker import MegatronPolicyWorkerImpl
        return MegatronPolicyWorkerImpl.configure_worker(*args, **kwargs)

    def __init__(self, config):
        from megatron.core import parallel_state as ps
        self.rank = int(os.environ['RANK'])
        self.device = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(self.device)
        dist.init_process_group('nccl', timeout=timedelta(minutes=5))
        m = config['megatron_cfg']
        if m.get('use_tp_pp_dp_mapping'):
            raise RuntimeError('Placement check must preserve the original logical rank order')
        ps.initialize_model_parallel(
            tensor_model_parallel_size=m['tensor_model_parallel_size'],
            pipeline_model_parallel_size=m['pipeline_model_parallel_size'],
            context_parallel_size=m['context_parallel_size'],
            expert_model_parallel_size=m['expert_model_parallel_size'],
            expert_tensor_parallel_size=m.get('expert_tensor_parallel_size'),
            order='tp-cp-ep-dp-pp',
            distributed_timeout_minutes=5,
        )
        self.groups = {key: dist.get_process_group_ranks(group) for key, group in (
            ('tp', ps.get_tensor_model_parallel_group()),
            ('cp', ps.get_context_parallel_group()),
            ('pp', ps.get_pipeline_model_parallel_group()),
            ('dp', ps.get_data_parallel_group()),
        )}

    def check(self):
        from megatron.core import parallel_state as ps
        rows = []
        for source in self.groups['pp']:
            for size in (10240, 178257920, 2542796800):
                value = torch.full((size // 2,), source + 1 if self.rank == source else 0,
                                   dtype=torch.bfloat16, device='cuda')
                torch.cuda.synchronize()
                start = time.monotonic()
                dist.broadcast(value, src=source, group=ps.get_pipeline_model_parallel_group())
                torch.cuda.synchronize()
                elapsed = time.monotonic() - start
                if not bool((value == source + 1).all()):
                    raise RuntimeError('PP broadcast changed payload bytes')
                rows.append(dict(source=source, bytes=size, elapsed_s=elapsed))
                del value
        return dict(passed=True, rank=self.rank, host=socket.gethostname(), device=self.device,
                    groups=self.groups, broadcasts=rows,
                    scope='Ray placement, native MCore initialization and BF16 broadcasts only')

    def close(self):
        from megatron.core import parallel_state as ps
        dist.barrier()
        ps.destroy_model_parallel()
        dist.destroy_process_group()


@ray.remote(num_cpus=1)  # pragma: no cover
class PlacementCheckWorker(PlacementCheckImpl):
    pass


def run(cluster, policy_config, output):
    from nemo_rl.distributed.ray_actor_environment_registry import ACTOR_ENVIRONMENT_REGISTRY
    from nemo_rl.distributed.worker_groups import RayWorkerBuilder, RayWorkerGroup
    from nemo_rl.models.policy.lm_policy import _policy_sharding_annotations, _node_local_model_parallel_bundles
    from img2blender.storage import write_json

    name = 'img2blender.rl.sc.placement_check.PlacementCheckWorker'
    ACTOR_ENVIRONMENT_REGISTRY[name] = os.environ['BLENDER_LEARNER_PYTHON']
    annotations = _policy_sharding_annotations(128, 4, 2, 2)
    cluster.get_placement_groups()
    bundles = _node_local_model_parallel_bundles(annotations, 16, cluster._sorted_bundle_indices)
    group = RayWorkerGroup(cluster, RayWorkerBuilder(name, policy_config), name_prefix='placement_check',
                           bundle_indices_list=bundles, sharding_annotations=annotations)
    try:
        rows = ray.get(group.run_all_workers_single_data('check'))
        if sorted(r['rank'] for r in rows) != list(range(128)):
            raise RuntimeError('Missing placement-check rank')
        if len({(r['host'], r['device']) for r in rows}) != 128:
            raise RuntimeError('Duplicate physical device placement')
        hosts = {r['rank']: r['host'] for r in rows}
        if any(len({hosts[i] for i in r['groups'][axis]}) != 1
               for r in rows for axis in ('tp', 'cp', 'pp')):
            raise RuntimeError('Model-parallel group still spans nodes')
        write_json(output / 'result.json', dict(passed=True, ranks=rows,
                   scope='native128 placement/MCore/broadcast only; no model, refit or logprob acceptance'))
    finally:
        group.shutdown(cleanup_method='close', timeout=60)
