# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
#     Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Continue a model lineage from its best weights with a fresh optimizer."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2) + '\n')
    pending.replace(path)


@dataclass(frozen=True)
class BestWarmStart:
    source_campaign: str
    source_task_id: int
    source_step: int
    model: str
    best_pointer_sha256: str
    model_metadata_sha256: str
    historical_valid_tokens: int
    reset_progress: bool = False
    best_pointer_snapshot: str | None = None
    source_model: str | None = None

    @property
    def training_start_step(self) -> int:
        """A new experiment starts at0 independently of its pretrained policy."""
        return 0 if self.reset_progress else self.source_step


def load_best_warm_start(campaign: Path, configuration: dict) -> BestWarmStart | None:
    manifest = configuration['vision2code_rl'].get('best_warm_start_manifest')
    if manifest is None or configuration['vision2code_rl'].get('resume_checkpoint') is not None:
        return None
    warm = BestWarmStart(**json.loads(Path(manifest).read_text()))
    if warm.source_step <= 0 or (
        not warm.reset_progress and warm.source_step >= configuration['grpo']['max_num_steps']
    ):
        raise ValueError('Best warm start requires a positive policy step below the target')
    parent = Path(warm.source_campaign)
    pointer = (Path(warm.best_pointer_snapshot) if warm.best_pointer_snapshot is not None
               else parent / 'best_validation_checkpoint.json')
    if warm.source_model is not None and warm.best_pointer_snapshot is None:
        raise ValueError('A copied pretrained model requires its pinned best-pointer snapshot')
    if hashlib.sha256(pointer.read_bytes()).hexdigest() != warm.best_pointer_sha256:
        raise ValueError('Pinned best-model pointer changed')
    best = json.loads(pointer.read_text())
    if (best['model'], best['step'], best['format']) != (
        warm.source_model or warm.model, warm.source_step, 'native_model_only'
    ):
        raise ValueError('Best-model identity does not match warm-start provenance')
    selection = json.loads((Path(warm.model) / 'selection.json').read_text())
    audit = json.loads((Path(warm.model) / 'cpu_storage_read_audit.json').read_text())
    if (selection.get('optimizer_absent') is not True or audit.get('passed') is not True
            or selection.get('step') != warm.source_step):
        raise ValueError('Warm start requires audited model-only storage')
    weights = Path(warm.model) / 'policy/weights'
    metadata = weights / 'iter_0000000/.metadata'
    if hashlib.sha256(metadata.read_bytes()).hexdigest() != warm.model_metadata_sha256:
        raise ValueError('Pinned best-model metadata changed')
    if configuration['policy'].get('pretrained_checkpoint') != dict(format='megatron_bridge', path=str(weights)):
        raise ValueError('Native policy must load the pinned best model as pretrained weights')
    if not warm.reset_progress:
        prefix = [json.loads((parent / f'training_step_{step:06d}_metrics.json').read_text())
                  for step in range(1, warm.source_step + 1)]
        if sum(row['global_valid_toks'] for row in prefix) != warm.historical_valid_tokens:
            raise ValueError('Warm-start model-lineage token history disagrees')
    return warm


def seed_warm_start_state(actor_args: Any, warm: BestWarmStart, run: Path) -> None:
    """Keep policy-step numbering while explicitly resetting optimizer and data."""
    state = actor_args.save_state
    if (actor_args.last_checkpoint_path is not None or state.current_step != 0
            or state.trainer_version not in (None, 0) or state.consumed_samples != 0
            or state.total_valid_tokens != 0):
        raise ValueError('Best warm start requires fresh controller/optimizer/data state')
    start = warm.training_start_step
    state.current_step = state.total_steps = state.trainer_version = start
    state.consumed_samples = 32 * start
    state.total_valid_tokens = 0 if warm.reset_progress else warm.historical_valid_tokens
    state.sampler_dispatch_index = start
    atomic(run / 'best_warm_start_input.json', dict(
        **asdict(warm), optimizer_reset=True, dataloader_reset=True, replay_reset=True,
        training_start_step=start,
        step_numbering=('New experiment steps from0; source policy step is provenance only'
                        if warm.reset_progress else
                        'Policy-lineage steps; current optimizer starts fresh at the pinned best model'),
    ))


def publish_warm_start_baseline(campaign: Path, warm: BestWarmStart, report: dict) -> None:
    """Select the actual loaded model after scoring it with the new harness."""
    if (report['step'] != warm.training_start_step or report['samples'] != 128
            or len(report['results']) != 128 or not math.isfinite(report['reward_mean'])):
        raise ValueError('Warm-start baseline requires a complete validation at its policy step')
    pointer = campaign / 'best_validation_checkpoint.json'
    if pointer.exists():
        raise FileExistsError('Warm-start baseline must not overwrite a published selection')
    atomic(pointer, dict(step=warm.training_start_step, reward_mean=report['reward_mean'],
                         model=warm.model, format='native_initial_model',
                         source_policy_step=warm.source_step,
                         training_start_step=warm.training_start_step,
                         source_task_id=warm.source_task_id))
