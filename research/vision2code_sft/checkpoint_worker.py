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

"""Native checkpoint-loading alternatives with effective-runtime receipts."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import ray
from efficiency_worker import EfficiencyWorkerImpl
from safe_gradient_worker import SafeGradientWorkerImpl
from nemo_rl.models.policy.workers.megatron_policy_worker import get_runtime_env_for_policy_worker


class TransportMixin:
    load_transport='gather_rounds'
    def __init__(self,*args,**kwargs):
        import megatron.bridge.training.checkpointing as bridge
        import nemo_rl.models.megatron.setup as setup
        from checkpoint_transport import configured
        out=Path(os.environ['BLENDER_RUN_ROOT'])/'checkpoint_transport';out.mkdir(parents=True,exist_ok=True)
        path=out/f'pid_{os.getpid()}.json';started=time.monotonic()
        receipt=dict(mode=self.load_transport,pid=os.getpid(),events=[],phase='initializing',
            source_hashes={str(Path(inspect.getfile(m)).resolve()):hashlib.sha256(Path(inspect.getfile(m)).read_bytes()).hexdigest()
                for m in [bridge,setup,configured]})
        def record(kind,value):
            receipt['events'].append(dict(kind=kind,**value));path.write_text(json.dumps(receipt,indent=2)+'\n')
        with configured(bridge,setup,self.load_transport,record):
            super().__init__(*args,**kwargs)
        if not any(e['kind']=='native_config' for e in receipt['events']):raise RuntimeError('Missing actual checkpoint config')
        if self.load_transport!='direct' and not any(e['kind']=='actual_strategy' for e in receipt['events']):
            raise RuntimeError('Missing actual checkpoint transport witness')
        receipt.update(phase='loaded',rank=self.rank,seconds=time.monotonic()-started)
        path.write_text(json.dumps(receipt,indent=2)+'\n')


class GatherEfficiencyImpl(TransportMixin,EfficiencyWorkerImpl):
    pass


class DirectProbeImpl(TransportMixin,SafeGradientWorkerImpl):
    load_transport='direct'


class DirectEfficiencyImpl(TransportMixin,EfficiencyWorkerImpl):
    load_transport='direct'


@ray.remote(runtime_env=get_runtime_env_for_policy_worker('megatron_policy_worker'))
class GatherEfficiencyWorker(GatherEfficiencyImpl):  # pragma: no cover
    pass


@ray.remote(runtime_env=get_runtime_env_for_policy_worker('megatron_policy_worker'))
class DirectProbeWorker(DirectProbeImpl):  # pragma: no cover
    pass


@ray.remote(runtime_env=get_runtime_env_for_policy_worker('megatron_policy_worker'))
class DirectEfficiencyWorker(DirectEfficiencyImpl):  # pragma: no cover
    pass
