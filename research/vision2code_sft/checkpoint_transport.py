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

"""Forward actual checkpoint transport through older Bridge load call sites.

The installed Bridge accepts the config field but omits it when constructing
FullyParallelLoadStrategyWrapper. Scope this compatibility fix to worker init;
do not modify shared SDK files or any model/optimizer arithmetic.
"""
from contextlib import contextmanager


@contextmanager
def configured(bridge,setup,mode,record):
    if mode not in ('broadcast','gather_rounds','direct'):raise ValueError('Unknown checkpoint transport')
    original_factory=setup._create_checkpoint_config
    original_wrapper=bridge.FullyParallelLoadStrategyWrapper
    def factory(*args,**kwargs):
        value=original_factory(*args,**kwargs)
        if mode=='direct':value.fully_parallel_load=False
        record('native_config',dict(fully_parallel_load=value.fully_parallel_load,
            requested_transport=mode))
        return value
    def wrapper(strategy,parallelization_group=None,do_cache_distribution=False,exchange_algo='broadcast',**kwargs):
        if mode=='direct':raise RuntimeError('Direct checkpoint load unexpectedly entered parallel exchange')
        value=original_wrapper(strategy,parallelization_group,do_cache_distribution,
            exchange_algo=mode,**kwargs)
        if value.exchange_algo!=mode:raise RuntimeError('Bridge ignored requested checkpoint exchange')
        record('actual_strategy',dict(requested_transport=mode,effective_exchange=value.exchange_algo))
        return value
    setup._create_checkpoint_config=factory
    bridge.FullyParallelLoadStrategyWrapper=wrapper
    try:yield
    finally:
        setup._create_checkpoint_config=original_factory
        bridge.FullyParallelLoadStrategyWrapper=original_wrapper
