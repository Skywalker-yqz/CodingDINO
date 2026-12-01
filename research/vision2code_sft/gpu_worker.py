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
"""H800 native Megatron SFT worker with repeated MTP and audited masks."""

from typing import Any

import ray
from vision2code_agentic_rl.training.worker import AlignedMegatronWorkerImpl


@ray.remote
class FullTraceGPUWorker(AlignedMegatronWorkerImpl):
    def __init__(self, *args: Any, **kwargs: Any):
        from dataset_helper_cache import install as install_helpers
        from mtp_runtime import before_model_setup

        install_helpers()
        self._mtp_runtime_contract = before_model_setup()
        from efficient_nll import install

        self._nll_contract = install()
        super().__init__(*args, **kwargs)
        from activation_offload import (
            install_checkpoint_input_offload,
        )
        from logits_offload import install_logits_cpu_offload

        self.checkpoint_input_offload_blocks = install_checkpoint_input_offload(
            self.model
        )
        install_logits_cpu_offload()
        from efficient_nll import install_cpu_offload

        install_cpu_offload()
        if not self.mtp_enabled or not self.delegate_mtp_loss_mask_to_model:
            raise ValueError(
                "Native repeated MTP and model-owned visual mask packing are required"
            )

    def validate_mtp_model(self):
        from mtp_runtime import validate_model

        return validate_model(self)

    def validate_nll(self):
        import torch.distributed as dist
        from efficient_nll import validate
        from megatron.core import parallel_state

        group = parallel_state.get_tensor_model_parallel_group()
        return validate(group, dist.get_rank(group), dist.get_world_size(group))

    def train(self, *args, **kwargs):
        from mtp_runtime import clear_step, collect_after_step, prepare_step

        data = kwargs.get("data", args[0] if args else None)
        prepare_step(self, data)
        try:
            result = super().train(*args, **kwargs)
            collect_after_step(self)
            return result
        finally:
            clear_step(self)
