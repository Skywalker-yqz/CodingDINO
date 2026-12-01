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

"""Check the code used by both driver and actor before launching any training."""
import hashlib
import json
from pathlib import Path


def verify() -> dict:
    """Require the admitted source identity, including PPU and NeMo dependencies."""
    project = Path(__file__).resolve().parent
    root = project.parents[1]
    manifest = json.loads((project / 'source_manifest.json').read_text())
    for name, expected in manifest['files'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Admitted training source changed: {name}; revalidate and freeze a new release')
    return {'passed': True, 'files': len(manifest['files']), 'sha256': hashlib.sha256((project / 'source_manifest.json').read_bytes()).hexdigest()}


if __name__ == '__main__':
    print(json.dumps(verify()))
