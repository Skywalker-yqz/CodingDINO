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

"""Qualified learner arithmetic plus bounded phase accounting.

CUDA events are recorded without per-operation synchronization. End-of-call
synchronization resolves the timings; nested scopes are not additive.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import ray
import torch
from safe_gradient_worker import SafeGradientWorkerImpl
from nemo_rl.models.policy.workers.megatron_policy_worker import get_runtime_env_for_policy_worker


class EfficiencyWorkerImpl(SafeGradientWorkerImpl):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._efficiency_events=[];self._efficiency_calls=0
        original=self.optimizer.step
        def optimizer_step(*a,**kw):
            with self._measure('optimizer_step_including_clip'):
                return original(*a,**kw)
        self.optimizer.step=optimizer_step
        original_start=self.model.start_grad_sync
        def start_grad_sync(*a,**kw):
            with self._measure('gradient_sync_including_phase_fences'):
                return original_start(*a,**kw)
        self.model.start_grad_sync=start_grad_sync
        frozen=[name for name,p in self.model.named_parameters() if not p.requires_grad]
        root=Path(os.environ['BLENDER_RUN_ROOT'])/'learner_profile';root.mkdir(parents=True,exist_ok=True)
        (root/f'rank_{self.rank}_initial.json').write_text(json.dumps(dict(rank=self.rank,
            parameters=sum(p.numel() for p in self.model.parameters()),frozen_parameters=frozen,
            full_parameter_training=not frozen,precision=self.cfg['precision']),indent=2))
        if frozen:raise ValueError('Full-parameter SFT cannot silently freeze model modules')

    @contextmanager
    def _measure(self,name):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        wall=time.monotonic();start.record()
        try:yield
        finally:
            end.record();self._efficiency_events.append((name,time.monotonic()-wall,start,end))

    def _flush(self,scope):
        torch.cuda.synchronize()
        self._efficiency_calls+=1
        rows=[dict(name=name,wall_seconds=wall,stream_event_seconds=a.elapsed_time(b)/1000)
              for name,wall,a,b in self._efficiency_events]
        self._efficiency_events.clear()
        output=Path(os.environ['BLENDER_RUN_ROOT'])/'learner_profile'/f'rank_{self.rank}_call_{self._efficiency_calls}.json'
        output.write_text(json.dumps(dict(rank=self.rank,scope=scope,events=rows,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
            nested_times_not_additive=True,scope_is_unprofiled_kernel_arithmetic=True),indent=2))

    def train(self,*args,**kwargs):
        torch.cuda.reset_peak_memory_stats()
        try:
            with self._measure('complete_train_call'):
                return super().train(*args,**kwargs)
        finally:self._flush('native SFT train; original forward/backward and safe gradient transport')

    def _train_microbatch_body(self,*args,**kwargs):
        with self._measure('split_forward_backward'):
            return super()._train_microbatch_body(*args,**kwargs)

    def _finish_train_step_body(self,*args,**kwargs):
        try:
            with self._measure('split_finish_step'):
                return super()._finish_train_step_body(*args,**kwargs)
        finally:self._flush('native split GRPO update')

    def sync_params_before_refit(self):
        try:
            with self._measure('post_update_parameter_allgather'):
                return super().sync_params_before_refit()
        finally:self._flush('parameter allgather before refit')


@ray.remote(runtime_env=get_runtime_env_for_policy_worker('megatron_policy_worker'))
class EfficiencyWorker(EfficiencyWorkerImpl):  # pragma: no cover
    pass
