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

"""Validate frozen paired inputs; never republish them from a training worker."""
import hashlib
import json
import os
from pathlib import Path
from settings import load_deployment

ROOT = load_deployment().data_root


def atomic(path: Path, value: object) -> None:
    """Write run evidence without leaving a partial JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def publish() -> None:
    """Compatibility entry name: admission only, no modification of source data."""
    c = load_deployment()
    ready = json.loads((ROOT / 'data/READY.json').read_text())
    for mode, expected in c.manifest_sha256.items():
        path = ROOT / 'data' / mode / 'manifest.json'
        content = path.read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        manifest = json.loads(content)
        if actual != expected or ready['manifest_sha256'][mode] != actual:
            raise ValueError(f'Frozen {mode} data identity changed')
        if manifest['supervision_revision'] != c.supervision_policy:
            raise ValueError('Loss policy differs from deployment')
        if manifest['unique_samples'] != c.expected_samples or set(manifest['order']) != set(manifest['rows']):
            raise ValueError('Source catalogue count or coverage changed')
