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

"""One resolved recipe, shared by preflight and the actual SFT driver."""
import os
from pathlib import Path
import yaml
from settings import PROJECT, load_deployment


def configuration_dict(out: Path, manifest: dict) -> dict:
    """Bind paths and mode without changing the inherited numerical settings."""
    c = load_deployment()
    value = yaml.safe_load((PROJECT / c.recipe).read_text())
    mode = manifest['mode']
    if mode not in c.manifest_sha256:
        raise ValueError('Unsupported training mode')
    policy = value['policy']
    # Bind the portable template to the deployment. Explicit values in older
    # recipes still pass through the original model identity check below.
    if policy['model_name'] == '${oc.env:V2C_MODEL_PATH}':
        policy['model_name'] = str(c.student)
    if policy['tokenizer']['name'] == '${oc.env:V2C_MODEL_PATH}':
        policy['tokenizer']['name'] = str(c.student)
    if policy['model_name'] != str(c.student) or policy['tokenizer']['name'] != str(c.student):
        raise ValueError('Student/config identity differs')
    if manifest['batch_size'] != policy['train_global_batch_size']:
        raise ValueError('Frozen shuffle batch size differs from recipe')
    if manifest['steps_per_epoch'] != value['sft']['max_num_steps']:
        raise ValueError('Data horizon changed; publish a matching LR/epoch recipe')
    if value['sft']['only_unmask_final'] or value['data']['shuffle']:
        raise ValueError('Use frozen full-trajectory masks and pre-shuffled batch order')
    if policy['megatron_cfg']['peft']['enabled']:
        raise ValueError('This admitted release is full-parameter SFT')
    kw = policy['tokenizer']['chat_template_kwargs']
    kw['enable_thinking'] = kw['preserve_thinking'] = mode == 'think'
    value['data']['train']['data_path'] = str(c.data_root / 'data' / mode)
    value['checkpointing']['checkpoint_dir'] = str(out / 'checkpoints')
    value['logger']['log_dir'] = str(out / 'logs')
    return value
