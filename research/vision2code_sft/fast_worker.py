# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SFT-only exact ordered-reduction tiling and packed metadata caching."""
import json
import os
from pathlib import Path
import ray
from checkpoint_worker import GatherEfficiencyImpl
from nemo_rl.models.policy.workers.megatron_policy_worker import get_runtime_env_for_policy_worker


class FastSFTImpl(GatherEfficiencyImpl):
    def __init__(self, *args, **kwargs):
        from resume_staging import seed_compiler_cache
        self._warm_cache = seed_compiler_cache()
        from torch._inductor import config
        config.triton.autotune_pointwise = False
        from param_gather_transport import install as install_param_gather
        self._param_gather_contract = install_param_gather()
        from te_sp_transport import install as install_te_sp
        self._te_sp_contract = install_te_sp()
        from dataset_helper_cache import install as install_dataset_helper
        self._dataset_helper_contract = install_dataset_helper()
        from mtp_runtime import before_model_setup
        self._mtp_runtime_contract = before_model_setup()
        super().__init__(*args, **kwargs)
        from sync_schedule import defer_gradient_sync
        self._sync_schedule = defer_gradient_sync(self.model)
        sync_root = Path(os.environ['BLENDER_RUN_ROOT'])/'sync_schedule'
        sync_root.mkdir(exist_ok=True)
        (sync_root/f'rank_{self.rank}.json').write_text(json.dumps(self._sync_schedule, indent=2))
        self._language_configs = []
        known = set()
        for name, module in self.model.named_modules():
            cfg = getattr(module, 'config', None)
            if 'language_model' in name and cfg is not None and hasattr(cfg, 'recompute_granularity') and id(cfg) not in known:
                known.add(id(cfg)); self._language_configs.append(cfg)
        if not self._language_configs:
            raise ValueError('Cannot identify actual language recomputation configurations')
        from conv_autotune_bucket import install as install_conv
        self._conv_contract = install_conv()
        self._install_phase_profile()
        from efficient_nll import install
        self._nll_contract = install(self._measure)
        from collective_profile import CollectiveProfile
        self._collective_profile = CollectiveProfile(self.rank)

    def _install_phase_profile(self):
        from functools import wraps
        import nemo_rl.models.policy.workers.megatron_policy_worker as worker
        import nemo_rl.models.megatron.train as train_module
        for module, name, scope in ((worker, 'megatron_forward_backward', 'forward_backward_including_finalize'),
                                   (train_module, 'prepare_packed_loss_input', 'nll_prepare')):
            original = getattr(module, name)
            @wraps(original)
            def measured(*a, _original=original, _scope=scope, **k):
                with self._measure(_scope): return _original(*a, **k)
            setattr(module, name, measured)
        configs = [self._get_model_config()]
        configs.extend(getattr(module, 'config', None) for module in self.model.modules())
        seen = set()
        for cfg in configs:
            if cfg is None or id(cfg) in seen or not callable(getattr(cfg, 'finalize_model_grads_func', None)):
                continue
            seen.add(id(cfg))
            original = cfg.finalize_model_grads_func
            def finalize(*a, _original=original, **k):
                from gradient_transport_v2.safe_gradient_collectives import phase_fence
                with self._measure('gradient_finalize_including_dp'):
                    phase_fence()
                    result = _original(*a, **k)
                    phase_fence()
                    return result
            cfg.finalize_model_grads_func = finalize
        root = Path(os.environ['BLENDER_RUN_ROOT'])/'phase_profile_contract'
        root.mkdir(exist_ok=True)
        (root/f'rank_{self.rank}.json').write_text(json.dumps(dict(wrapped_finalizer_configs=len(seen),
            cpu_pointwise_autotune=False, warm_cache=self._warm_cache, param_gather=self._param_gather_contract, te_sp=self._te_sp_contract, dataset_helper=self._dataset_helper_contract)))

    def install_layer_trace(self, selected):
        from img2blender.rl.sdk22.shared import native_language_ordered_tp as language
        from img2blender.rl.sdk22.shared import native_vision_ordered_tp_v2 as vision
        before = language.ordered_sum, language.ordered_reduce_scatter
        old_vision = vision.ordered_sum
        def larger_sum(x, group=None, block_rows=1024):
            return before[0](x, group, block_rows=1024)
        def larger_scatter(x, group=None, block_rows=1024):
            return before[1](x, group, block_rows=1024)
        def larger_vision(x, group=None, block_rows=256):
            return old_vision(x, group, block_rows=256)
        language.ordered_sum, language.ordered_reduce_scatter = larger_sum, larger_scatter
        vision.ordered_sum = larger_vision
        try:
            contract = super().install_layer_trace(selected)
        finally:
            language.ordered_sum, language.ordered_reduce_scatter = before
        from sequence_metadata import install
        contract['sft_efficiency'] = dict(language_rows=1024, vision_rows=256,
            tp_reductions='original ascending BF16 sum; baseline small communication tiles', metadata=install(self.model),
            loss_chunk=self.cfg['logprob_chunk_size'], activation_recomputation='full; original memory bound',
            native_tp_bf16=False, pointwise_autotune=False)
        mode = os.environ['V2C_CP_KV_TRANSPORT']
        if mode == 'paired_synchronous':
            from cp_kv_transport import install as install_cp_kv
            contract['sft_efficiency']['cp_kv'] = install_cp_kv(self.model)
        elif mode == 'functional':
            contract['sft_efficiency']['cp_kv'] = dict(policy='original_functional_k_v')
        else:
            raise ValueError('Unknown context-parallel K/V transport')
        from gradient_transport_v2 import safe_gradient_collectives as transport
        previous = transport.chunked_reduce_scatter
        self._original_gradient_transport = previous
        def bounded(output, source, *, group, op, max_packed_elements=16*1024*1024):
            return previous(output, source, group=group, op=op, max_packed_elements=max_packed_elements)
        transport.chunked_reduce_scatter = bounded
        contract['sft_efficiency']['gradient_workspace_bytes'] = 64*1024*1024
        return contract

    def validate_sft_optimizations(self):
        import torch
        from megatron.core import parallel_state as ps
        from img2blender.rl.sdk22.shared.ordered_row_collectives import ordered_reduce_scatter, ordered_sum
        from nemo_rl.distributed.model_utils import _tp_target_logprobs
        from sequence_metadata import CACHE, SequenceMetadata
        before_rng = torch.cuda.get_rng_state().clone()
        group = ps.get_tensor_model_parallel_group()
        generator = torch.Generator(device='cuda')
        generator.manual_seed(417 + ps.get_tensor_model_parallel_rank())
        x = torch.randn((8208, 512), device='cuda', dtype=torch.bfloat16, generator=generator)
        for operation in (ordered_reduce_scatter, ordered_sum):
            a, b = operation(x, group, block_rows=1024), operation(x, group, block_rows=1024)
            if not torch.equal(a, b):
                raise ValueError('Changed ordered reduction value')
        import torch.distributed as dist
        parts = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, x, group=group)
        reference = torch.stack([t.float() for t in parts]).sum(0)
        native = x.clone()
        dist.all_reduce(native, group=group)
        relative_rms = float((native.float()-reference).square().mean().sqrt()/reference.square().mean().sqrt())
        if not torch.isfinite(native).all() or relative_rms > .01:
            raise ValueError('Native TP collective failed BF16 arithmetic validation')
        logits = torch.randn((1, 1027, 128), device='cuda', generator=generator)
        targets = (torch.arange(1027, device='cuda') % (128 * ps.get_tensor_model_parallel_world_size())).reshape(1, -1)
        values, grads = [], []
        rank = ps.get_tensor_model_parallel_rank()
        for chunk in (512, 4096):
            z = logits.detach().clone().requires_grad_()
            lp = _tp_target_logprobs(z, targets, vocab_start_index=rank*128,
                vocab_end_index=(rank+1)*128, tp_group=group, chunk_size=chunk)
            lp.sum().backward()
            values.append(lp.detach()); grads.append(z.grad.detach())
        torch.testing.assert_close(values[0], values[1], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(grads[0], grads[1], rtol=1e-6, atol=1e-6)
        local = SequenceMetadata()
        cu = torch.tensor([0, 16, 32], device='cuda', dtype=torch.int32)
        assert local.resolve(cu, None, 32, 'probe', 2) is cu
        assert local.resolve(cu, None, 32, 'probe', 2) is cu
        cu[-1] = 33
        try:
            local.resolve(cu, None, 32, 'probe', 2)
        except ValueError:
            pass
        else:
            raise ValueError('Metadata cache accepted mutated tensor')
        assert torch.equal(before_rng, torch.cuda.get_rng_state())
        from efficient_nll import validate
        nll_records = validate(group, rank, ps.get_tensor_model_parallel_world_size())
        from gradient_transport_v2 import safe_gradient_collectives as transport
        dp = ps.get_data_parallel_group(with_context_parallel=True)
        world = dist.get_world_size(dp)
        shard = (64*1024*1024)//world + 1
        transport.phase_fence()
        source = torch.full((world*shard,), float(dist.get_rank(dp)+1), device='cuda', dtype=torch.float32)
        reference = torch.empty(shard, device='cuda'); fast = torch.empty_like(reference)
        self._original_gradient_transport(reference, source, group=dp, op=dist.ReduceOp.SUM)
        transport.chunked_reduce_scatter(fast, source, group=dp, op=dist.ReduceOp.SUM)
        transport.phase_fence()
        if not torch.equal(reference, fast) or not bool((fast==world*(world+1)/2).all()):
            raise ValueError('Larger bounded gradient transport failed real DP reduction')
        assert torch.equal(before_rng, torch.cuda.get_rng_state())
        result = dict(rank=self.rank, passed=True, ordered_reduction_bitwise_equal=True,
            native_tp_relative_rms_error=relative_rms, actual_tp_policy='original ascending BF16 sum; baseline small communication tiles',
            nll_backward=nll_records, bounded_gradient_workspace_bytes=64*1024*1024,
            bounded_gradient_transport_passed=True,
            effective_gradient_schedule=self._sync_schedule,
            logprob_max_diff=float((values[0]-values[1]).abs().max()),
            gradient_max_diff=float((grads[0]-grads[1]).abs().max()),
            metadata_invalidation_passed=True, global_rng_unchanged=True,
            contract=self._qualified_alignment_contract['sft_efficiency'])
        root = Path(os.environ['BLENDER_RUN_ROOT'])/'optimization_validation'
        root.mkdir(exist_ok=True)
        (root/f'rank_{self.rank}.json').write_text(json.dumps(result, indent=2))
        from validate_loss import validate
        result['packed_loss_audit'] = validate()
        (root/f'rank_{self.rank}.json').write_text(json.dumps(result, indent=2))
        result['conv_autotune_bucket'] = self._conv_contract
        (root/f'rank_{self.rank}.json').write_text(json.dumps(result, indent=2))
        self._efficiency_events.clear()
        return result

    def validate_mtp_model(self):
        from mtp_runtime import validate_model
        return validate_model(self)

    def train(self, *args, **kwargs):
        import torch
        data = kwargs.get('data', args[0] if args else None)
        maximum = int(data['input_lengths'].max())
        pixels = data.get('pixel_values')
        patch_rows = max((t.shape[0] for t in pixels.tensors if t is not None), default=0) if pixels is not None else 0
        # Only skip redundant full-layer forward passes for bounded, small
        # multimodal batches. Long trajectories keep the original memory bound.
        no_recompute = False
        for cfg in self._language_configs:
            cfg.recompute_granularity = None if no_recompute else 'full'
        out = Path(os.environ['BLENDER_RUN_ROOT'])/'adaptive_recompute'
        out.mkdir(exist_ok=True)
        (out/f'rank_{self.rank}.json').write_text(json.dumps(dict(maximum_length=maximum,
            maximum_pixel_patch_rows=patch_rows, full_recompute=not no_recompute,
            actual_config_count=len(self._language_configs))))
        from operator_profile import call
        from mtp_runtime import prepare_step
        prepare_step(self, data)
        self._collective_profile.begin()
        try:
            if os.environ['V2C_SFT_PROGRESS_OBSERVATIONS'] == '1':
                from progress_pulse import pulse
                with pulse(self):
                    result = call(self, super().train, *args, **kwargs)
            else:
                result = call(self, super().train, *args, **kwargs)
            from mtp_runtime import collect_after_step
            collect_after_step(self)
        finally:
            self._collective_profile.end()
            from mtp_runtime import clear_step
            clear_step(self)
        from sequence_metadata import CACHE
        root = Path(os.environ['BLENDER_RUN_ROOT'])/'metadata_profile'
        root.mkdir(exist_ok=True)
        (root/f'rank_{self.rank}.json').write_text(json.dumps(CACHE.statistics(), indent=2))
        from conv_autotune_bucket import statistics
        root = Path(os.environ['BLENDER_RUN_ROOT'])/'conv_autotune_profile'
        root.mkdir(exist_ok=True)
        (root/f'rank_{self.rank}_step_{self._collective_profile.step}.json').write_text(json.dumps(statistics(),indent=2))
        return result


@ray.remote(runtime_env=get_runtime_env_for_policy_worker('megatron_policy_worker'))
class FastSFTWorker(FastSFTImpl):
    pass
