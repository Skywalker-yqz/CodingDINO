"""Frozen first-layer GDN operands; diagnostic only, check output neutrality."""
import inspect
from pathlib import Path

import ray
import torch

from img2blender.rl.sdk22.sdk22_worker import NativeFixedL2CPWorkerImpl
from nemo_rl.models.policy.workers.megatron_policy_worker import get_runtime_env_for_policy_worker


class FailedNativeComponentsImpl(NativeFixedL2CPWorkerImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from megatron.core import parallel_state as ps
        from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
        self.failed_components = {}
        self.failed_component_metadata = dict(tp=ps.get_tensor_model_parallel_rank(),
            cp=ps.get_context_parallel_rank(), pp=ps.get_pipeline_model_parallel_rank())
        for name, module in self.model.named_modules():
            if (not isinstance(module, GatedDeltaNet) or ps.get_pipeline_model_parallel_rank() != 0
                    or 'language_model.decoder.layers.' not in name
                    or not name.endswith('layers.0.self_attention')):
                continue
            original = module.gated_delta_rule
            self.failed_component_metadata.update(module=name, core_file=inspect.getsourcefile(original),
                core_name=original.__qualname__, deterministic=module.config.deterministic_mode,
                pre_fusion=module.config.gdn_pre_gated_delta_rule_fusion,
                beta_fp32=module.config.gdn_gate_beta_in_fp32)
            prepare = module._prepare_input_for_gated_delta_rule
            split_size = module.qk_dim_local_tp // module.cp_size // module.key_head_dim
            width = module.key_head_dim

            def capture_prepare(*args, _original=prepare, _split=split_size, _width=width, **kwargs):
                qkv = args[0] if args else kwargs['qkv']
                batch = args[4] if len(args)>4 else kwargs['batch']
                length = args[5] if len(args)>5 else kwargs['seq_len']
                if 'raw_q' not in self.failed_components:
                    raw = qkv[..., :2*_split*_width].reshape(batch,length,2*_split,_width)
                    self.failed_components['raw_q'] = raw[:,:,:_split].detach().clone()
                    self.failed_components['raw_k'] = raw[:,:,_split:].detach().clone()
                return _original(*args, **kwargs)

            module._prepare_input_for_gated_delta_rule = capture_prepare

            def capture_core(*args, _original=original, **kwargs):
                assert not args
                if 'q' not in self.failed_components:
                    self.failed_components.update({k: v.detach().clone() for k, v in kwargs.items()
                                                   if torch.is_tensor(v)})
                result = _original(**kwargs)
                if 'core_output' not in self.failed_components:
                    self.failed_components['core_output'] = result[0].detach().clone()
                return result

            module.gated_delta_rule = capture_core

    def export_failed_components(self, output):
        import torch.distributed as dist
        path = Path(output) / f'native_components_{dist.get_rank()}.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(metadata=self.failed_component_metadata,
                        tensors={k: v.cpu() for k, v in self.failed_components.items()}), path)
        return str(path)


@ray.remote(runtime_env=get_runtime_env_for_policy_worker('megatron_policy_worker'))
class FailedNativeComponentsWorker(FailedNativeComponentsImpl):  # pragma: no cover
    pass
