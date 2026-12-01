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

"""Stage a completed native checkpoint without modifying its source."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def stage(out, mode, manifest):
    value = os.environ.get('V2C_RESUME_CHECKPOINT')
    if not value:
        return None
    source = Path(value).resolve()
    run = source.parent.parent
    identity = json.loads((run/'identity.json').read_text())
    if identity['mode'] != mode or identity['selection_identity'] != manifest['selection_identity']:
        raise ValueError('Resume checkpoint is for a different data/mode identity')
    if not identity['full_parameters'] or not identity['no_target_truncation']:
        raise ValueError('Unexpected source training objective')
    paused = json.loads((run/'paused_checkpoint.json').read_text())
    info = json.loads((source/'training_info.json').read_text())
    if paused['steps'] != info['total_steps'] or source.name != f"step_{paused['steps']}":
        raise ValueError('Source checkpoint has not completed a controlled save')
    previous_path = Path(identity['config']['data']['train']['data_path'])/'manifest.json'
    previous_bytes = previous_path.read_bytes()
    if hashlib.sha256(previous_bytes).hexdigest() != identity['token_manifest_sha256']:
        raise ValueError('Original checkpoint data manifest changed')
    previous = json.loads(previous_bytes)
    consumed = info['consumed_samples']
    if previous['order'][:consumed] != manifest['order'][:consumed]:
        raise ValueError('Rebatching changed already-trained prefix')
    if set(previous['rows']) != set(manifest['rows']):
        raise ValueError('Rebatching changed sample membership')
    target = out/'checkpoints'/source.name
    receipt = out/'resume_staging.json'
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old['source'] != str(source) or not target.exists():
            raise ValueError('Conflicting resume staging')
        return old
    temp = target.with_name('.staging_'+source.name)
    if temp.exists() or target.exists():
        raise ValueError('Unconfirmed previous checkpoint staging; manual audit required')
    target.parent.mkdir(parents=True, exist_ok=True)
    counts = dict(hardlinked_files=0, copied_files=0, bytes=0)
    def immutable_copy(src, dst):
        counts['bytes'] += os.stat(src).st_size
        # Tensor shards are immutable after the native finalization receipt.
        # Keep small control files independent from the retained old run.
        if os.stat(src).st_size >= 1024*1024:
            os.link(src, dst)
            counts['hardlinked_files'] += 1
        else:
            shutil.copy2(src, dst)
            counts['copied_files'] += 1
        return dst
    shutil.copytree(source, temp, copy_function=immutable_copy)
    temp.rename(target)
    result = dict(at=time.time(), source=str(source), target=str(target),
        total_steps=info['total_steps'], consumed_samples=info['consumed_samples'],
        data_loader_sha256=hashlib.sha256((target/'train_dataloader.pt').read_bytes()).hexdigest(),
        source_not_modified=True, includes_optimizer=True, **counts)
    receipt.write_text(json.dumps(result, indent=2))
    return result


def seed_compiler_cache():
    value = os.environ.get('V2C_WARM_CACHE_MANIFEST')
    if not value:
        return None
    import socket
    rank = int(os.environ['RANK'])
    sources = json.loads(Path(value).read_text())
    entry = sources[str(rank)]
    source = Path(entry['root'])
    root = Path(os.environ['BLENDER_COMPILER_CACHE_ROOT'])/socket.gethostname()/'learner'/str(os.getpid())
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if (source/'inductor').exists():
        shutil.copytree(source/'inductor', root/'inductor', dirs_exist_ok=True,
            ignore=shutil.ignore_patterns('*.lock', '*.tmp', 'locks'))
    # This PPU Triton runtime appends host/PID even under an actor-isolated
    # cache root. Remap the completed owner's subtree to the new owner.
    old_triton = source/'triton'/entry['host']/str(entry['pid'])
    new_triton = root/'triton'/socket.gethostname()/str(os.getpid())
    if old_triton.exists():
        shutil.copytree(old_triton, new_triton, dirs_exist_ok=True,
            ignore=shutil.ignore_patterns('*.lock', '*.tmp', 'locks'))
    result = dict(source=str(source), target=str(root), rank=rank,
                  seconds=time.monotonic()-started, separate_writable_cache=True)
    (root/'warm_start.json').write_text(json.dumps(result, indent=2))
    return result
