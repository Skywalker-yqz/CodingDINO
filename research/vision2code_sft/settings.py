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

"""Explicit deployment configuration for the inherited PPU SFT recipe."""
import argparse
import json
import os
from pathlib import Path
import shlex
from typing import Literal
from pydantic import BaseModel, ConfigDict

PROJECT = Path(__file__).resolve().parent
REPOSITORY = PROJECT.parents[1]
DEFAULT_DEPLOYMENT = PROJECT / 'configs/deployment.json'


class Deployment(BaseModel):
    """Paths and input identity, independent of model hyperparameters in YAML."""
    model_config = ConfigDict(extra='forbid')
    schema_version: int
    supervision_policy: str
    data_root: Path
    output_root: Path
    student: Path
    expected_samples: int
    model_cache_root: Path
    pretrained_conversion_cache: Path
    recipe: str
    runtime: Path
    uv: Path
    cpu_python: Path
    transport_profile: str
    socket_ifname: str
    collective_channels: Literal[1, 2, 4, 8] = 1
    dataset_helper_cache_root: Path | None = None
    # Device keeps legacy waits; stream waits only for SP activation copies.
    activation_gather_completion: Literal["device", "stream"] = "device"
    context_kv_transport: Literal["functional", "paired_synchronous"] = "functional"
    progress_observations: bool = False
    manifest_sha256: dict[str, str]


def load_deployment() -> Deployment:
    """Load one explicit config; reject output paths overlapping frozen data."""
    path = Path(os.environ['V2C_SFT_DEPLOYMENT']) if 'V2C_SFT_DEPLOYMENT' in os.environ else DEFAULT_DEPLOYMENT
    value = Deployment.model_validate_json(path.read_text())
    if value.schema_version != 1 or value.supervision_policy != 'all_native_llm_outputs_v1':
        raise ValueError('Unsupported deployment/schema or supervision policy')
    if not value.output_root.is_absolute() or value.output_root.is_relative_to(value.data_root) or value.data_root.is_relative_to(value.output_root):
        raise ValueError('Run outputs must be separate from frozen input data')
    if not value.manifest_sha256 or not set(value.manifest_sha256) <= {'think', 'no_think'}:
        raise ValueError('Pin one or both supported training mode manifests')
    return value


def shell_environment() -> dict[str, str]:
    """Return quoted shell setup values before the numerical runtime is sourced."""
    c = load_deployment()
    mode = os.environ['V2C_SFT_MODE']
    if mode not in c.manifest_sha256:
        raise ValueError('Mode must be think or no_think')
    return {
        'V2C_SFT_DATA_ROOT': str(c.data_root),
        'V2C_MODEL_PATH': str(c.student),
        'IMG2BLENDER_ARTIFACTS': str(c.output_root),
        'NEMO_RL_CODE_ROOT': str(REPOSITORY),
        'BLENDER_SC_BASE_MODEL_CACHE': str(c.pretrained_conversion_cache),
        'V2C_MTP_CONVERSION_ROOT': str(c.model_cache_root / mode / 'mtp13'),
        'V2C_TRANSPORT_PROFILE': c.transport_profile,
        'V2C_SOCKET_IFNAME': c.socket_ifname,
        'V2C_COLLECTIVE_CHANNELS': str(c.collective_channels),
        'V2C_TE_SP_COMPLETION_SCOPE': c.activation_gather_completion,
        'V2C_DATASET_HELPER_CACHE': str(c.dataset_helper_cache_root if c.dataset_helper_cache_root is not None else c.output_root / 'cache/dataset_helpers'),
        'V2C_CP_KV_TRANSPORT': c.context_kv_transport,
        'V2C_SFT_PROGRESS_OBSERVATIONS': '1' if c.progress_observations else '0',
        'V2C_UV': str(c.uv),
        'V2C_SDK22_RUNTIME': str(c.runtime),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', action='store_true')
    args = parser.parse_args()
    if args.env:
        for name, value in shell_environment().items():
            print(f'export {name}={shlex.quote(value)}')
    else:
        print(load_deployment().model_dump_json(indent=2))


if __name__ == '__main__':
    main()
