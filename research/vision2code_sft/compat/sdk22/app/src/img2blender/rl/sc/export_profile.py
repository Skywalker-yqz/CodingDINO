"""One-pass native source export profiling; no rollout or optimizer update."""
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import ray
import torch

from img2blender.rl.sdk22.sdk22_worker import NativeFixedL2CPWorkerImpl
from nemo_rl.models.policy.workers.megatron_policy_worker import get_runtime_env_for_policy_worker


def profile_policy_config():
    """Use the same schema and derived Megatron horizon as SingleController."""
    from omegaconf import OmegaConf
    from img2blender.rl.arrow_compat import install
    install()
    from nemo_rl.utils.config import load_config, register_omegaconf_resolvers
    from nemo_rl.algorithms.single_controller_utils import MasterConfig
    from nemo_rl.algorithms.single_controller_utils.setup import _maybe_inject_megatron_train_iters

    register_omegaconf_resolvers()
    raw = OmegaConf.to_container(load_config(os.environ['IMG2BLENDER_TRAIN_CONFIG']), resolve=True)
    master = MasterConfig(**raw)
    _maybe_inject_megatron_train_iters(master)
    policy = master.policy
    if policy['megatron_cfg']['train_iters'] != max(master.grpo.max_num_steps, 1):
        raise RuntimeError('Source profile must retain the configured GRPO scheduler horizon')
    policy['generation']['colocated']['enabled'] = False
    # MasterConfig normalizes nested draft settings into typed objects. Use
    # its supported JSON form for the diagnostic receipt; Policy reconstructs
    # those typed settings through its normal config coercion on construction.
    return master.model_dump(mode='json')['policy']


class ExportProfileImpl(NativeFixedL2CPWorkerImpl):
    @torch.no_grad()
    def profile_source_export(self, directory):
        from img2blender.storage import write_json

        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        report = dict(rank=self.rank, host=socket.gethostname(), passed=False,
                      scope='source export only; per-tensor fence; no model/logprob acceptance')
        owner = next(self.model.parameters()).device
        if owner.type != 'cuda':
            raise RuntimeError('Source export diagnostic requires GPU-resident model weights')
        torch.cuda.set_device(owner)
        report['owning_device'] = str(owner)
        import torch.distributed as dist
        from megatron.core import parallel_state as ps
        report['use_tp_pp_dp_mapping'] = self.megatron_cfg.dist.use_tp_pp_dp_mapping
        report['groups'] = {
            label: dist.get_process_group_ranks(group)
            for label, group in (
                ('tp', ps.get_tensor_model_parallel_group()),
                ('cp', ps.get_context_parallel_group()),
                ('pp', ps.get_pipeline_model_parallel_group()),
                ('dp', ps.get_data_parallel_group()),
            )
        }
        progress = root / f'rank_{self.rank}.progress.json'
        write_json(progress, dict(report, phase='metadata_start'))
        self.refit_payload_mode = 'hf_export'
        self.refit_param_info_mcore = self._calculate_refit_param_info()
        report['metadata_s'] = time.monotonic() - started
        rows, cpu_s, fence_s = [], 0.0, 0.0
        iterator = iter(self._iter_params_with_optional_kv_scales())
        write_json(progress, dict(report, phase='export_start'))
        last_write = time.monotonic()
        while True:
            begin = time.monotonic()
            try:
                name, tensor = next(iterator)
            except StopIteration:
                break
            returned = time.monotonic()
            torch.cuda.current_stream().synchronize()
            fenced = time.monotonic()
            cpu_s += returned - begin
            fence_s += fenced - returned
            rows.append(dict(name=name, shape=list(tensor.shape), dtype=str(tensor.dtype),
                             bytes=tensor.nbytes, next_s=returned-begin, fence_s=fenced-returned))
            if fenced - last_write >= 15:
                write_json(progress, dict(report, phase='exporting', count=len(rows),
                           last_name=name, elapsed_s=fenced-started, next_s=cpu_s, fence_s=fence_s))
                last_write = fenced
        metadata = [{k: row[k] for k in ('name', 'shape', 'dtype', 'bytes')} for row in rows]
        report.update(passed=True, tensors=len(rows), exported_bytes=sum(r['bytes'] for r in rows),
                      next_s=cpu_s, fence_s=fence_s, elapsed_s=time.monotonic()-started,
                      metadata_sha256=hashlib.sha256(json.dumps(
                          {row['name']: row for row in metadata}, sort_keys=True).encode()).hexdigest(),
                      tensors_profile=rows)
        write_json(root / f'rank_{self.rank}.json', report)
        write_json(progress, {k: v for k, v in report.items() if k != 'tensors_profile'})
        return {k: v for k, v in report.items() if k != 'tensors_profile'}


@ray.remote(runtime_env=get_runtime_env_for_policy_worker('megatron_policy_worker'))  # pragma: no cover
class ExportProfileWorker(ExportProfileImpl):
    pass


def main(address):
    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
    from nemo_rl.distributed.ray_actor_environment_registry import ACTOR_ENVIRONMENT_REGISTRY
    from nemo_rl.models.policy.lm_policy import Policy
    from img2blender.storage import write_json

    policy_config = profile_policy_config()
    name = 'img2blender.rl.sc.export_profile.ExportProfileWorker'
    policy_config['worker_extension_cls_fqn'] = name
    ACTOR_ENVIRONMENT_REGISTRY[name] = os.environ['BLENDER_LEARNER_PYTHON']
    out = Path(os.environ['BLENDER_RUN_ROOT']) / 'source_export'
    out.mkdir(parents=True, exist_ok=True)
    ray.init(address=address, runtime_env={'env_vars': dict(os.environ)})
    policy = None
    try:
        cluster = RayVirtualCluster(name='source_export_control', bundle_ct_per_node_list=[16]*8,
                                   num_gpus_per_node=16, max_colocated_worker_groups=1)
        if os.environ.get('IMG2BLENDER_SC_PLACEMENT_ONLY') == '1':
            from img2blender.rl.sc.placement_check import run
            run(cluster, policy_config, out)
            return
        processor = get_tokenizer(policy_config['tokenizer'], get_processor=True)
        write_json(out / 'config.json', dict(policy=policy_config,
                   diagnostic_only=True, no_optimizer=True, no_reference=True,
                   no_vllm=True, no_trajectory_or_logprob_acceptance=True))
        policy = Policy(cluster=cluster, config=policy_config, tokenizer=processor.tokenizer,
                        processor=processor, init_optimizer=False, init_reference_model=False,
                        worker_extension_cls_fqn=name)
        rows = ray.get(policy.worker_group.run_all_workers_single_data(
            'profile_source_export', directory=str(out)))
        if sorted(r['rank'] for r in rows) != list(range(128)):
            raise RuntimeError('Missing source export rank')
        if len({r['metadata_sha256'] for r in rows}) != 1:
            raise RuntimeError('Exported weight names/shapes/dtypes differ across source ranks')
        if policy_config['megatron_cfg'].get('use_tp_pp_dp_mapping') or policy_config['megatron_cfg'].get('node_local_model_parallel'):
            hosts = {r['rank']: r['host'] for r in rows}
            if any(len({hosts[i] for i in r['groups']['pp']}) != 1 for r in rows):
                raise RuntimeError('Requested node-local PP mapping was not realized')
        write_json(out / 'result.json', dict(passed=True, scope='source export only', ranks=rows))
    finally:
        if policy is not None:
            policy.shutdown()
        ray.shutdown()


if __name__ == '__main__':
    import sys
    main(sys.argv[1])
