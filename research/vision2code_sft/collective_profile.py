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

"""Bounded asynchronous CUDA-event sampling, no Kineto/device trace buffer.

Only ranks 0 and 64 collect at most 128 timings per operation per step.
Overlapping/nested durations are not additive and cannot be a step percentage.
"""
from collections import defaultdict
from functools import wraps
import json
import os
from pathlib import Path
import time


class CollectiveProfile:
    def __init__(self, rank):
        self.rank=rank;self.active=False;self.rows=[];self.counts=defaultdict(int)
        self.step=0
        if rank not in (0,64):
            return
        import torch.distributed as dist
        for name in ('all_to_all_single','all_gather_into_tensor','all_gather',
                     'reduce_scatter_tensor','all_reduce','batch_isend_irecv'):
            if not hasattr(dist,name):
                continue
            original=getattr(dist,name)
            @wraps(original)
            def observed(*args,_name=name,_original=original,**kwargs):
                if not self.active:
                    return _original(*args,**kwargs)
                self.counts[_name]+=1
                if self.counts[_name]>128:
                    return _original(*args,**kwargs)
                import torch
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start=time.monotonic();a.record()
                try:
                    return _original(*args,**kwargs)
                finally:
                    b.record();self.rows.append((_name,time.monotonic()-start,a,b))
            setattr(dist,name,observed)

    def begin(self):
        self.step+=1;self.active=self.rank in (0,64);self.rows=[];self.counts.clear()

    def end(self):
        self.active=False
        if self.rank not in (0,64):
            return
        import torch
        torch.cuda.synchronize()
        grouped=defaultdict(lambda:dict(sampled_calls=0,host_seconds=0.,current_stream_seconds=0.))
        for name,wall,a,b in self.rows:
            group=grouped[name];group['sampled_calls']+=1;group['host_seconds']+=wall
            group['current_stream_seconds']+=a.elapsed_time(b)/1000
        out=Path(os.environ['BLENDER_RUN_ROOT'])/'collective_profile';out.mkdir(exist_ok=True)
        (out/f'rank_{self.rank}_step_{self.step}.json').write_text(json.dumps(dict(
            rank=self.rank,step=self.step,counts=dict(self.counts),samples=dict(grouped),
            bounded_events=True,durations_not_additive=True,
            async_work_may_run_on_other_stream=True,not_a_complete_kernel_trace=True),indent=2))
